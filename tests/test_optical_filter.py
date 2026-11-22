"""Optical-filter physics and its integration with statistical ASE & coherent Rx."""
import math

import numpy as np
import pytest

from foc import (
    SimulationGrid, OpticalSignal, JonesOpticalSignal, OpticalNoise,
    SpectralOpticalNoise, OpticalFilter, EDFA, FiberSpan, NoiseBudgetAnalyzer,
    ReceiverNoise, ElectricalLowPassFilter, Laser,
)


def grid(fs=128e9, n=8192):
    return SimulationGrid(fs, n, optical_reference_frequency_hz=193.4e12)


def field(power, g=None):
    g = grid() if g is None else g
    return OpticalSignal(np.full(g.N, math.sqrt(power), dtype=complex), g)


@pytest.mark.parametrize('response,order', [
    ('rectangular',2), ('gaussian',2), ('supergaussian',2), ('supergaussian',4)
])
def test_passband_full_width_and_loss(response,order):
    filt=OpticalFilter(20e9, response=response, order=order, insertion_loss_db=2)
    freqs=np.array([0.,-10e9,+10e9])
    p=filt.power_response(freqs)
    assert p[0] == pytest.approx(10**(-.2))
    if response=='rectangular':
        assert p[1] == pytest.approx(10**(-.2))
        assert p[2] == pytest.approx(10**(-.2))
    else:
        assert p[1] == pytest.approx(10**(-.2)/2)
        assert p[2] == pytest.approx(10**(-.2)/2)


def test_bpf_dc_signal_and_center_offset():
    g=grid()
    x=field(.001,g)
    f=OpticalFilter(18e9, response='rectangular', center_offset_hz=24e9)
    assert f.filter_signal(x).average_power < 1e-25
    f0=OpticalFilter(18e9, response='rectangular')
    assert f0.filter_signal(x).average_power == pytest.approx(.001,rel=1e-12)
    assert f0.filter_signal(x).grid is g


def test_gaussian_fwhm_acts_on_sideband():
    g=grid()
    v=np.sqrt(.001)*np.exp(2j*np.pi*10e9*g.t)
    s=OpticalSignal(v,g)
    out=OpticalFilter(20e9,response='gaussian').filter_signal(s)
    assert out.average_power == pytest.approx(.0005,rel=1e-12)


def test_jones_filter_preserves_polarization():
    g=grid()
    x=field(.0005,g)
    y=OpticalSignal(x.samples*1j,g)
    j=JonesOpticalSignal(x,y)
    out=OpticalFilter(20e9,response='gaussian',insertion_loss_db=3).filter_signal(j)
    assert out.average_power == pytest.approx(j.average_power*10**(-.3),rel=1e-12)
    assert np.allclose(out.y.samples,1j*out.x.samples)


def test_rectangular_physical_ase_power_and_in_grid_samples():
    g=grid()
    original=OpticalNoise(2e-17,5e12)
    after=OpticalFilter(20e9,response='rectangular').filter_noise(original)
    assert after.total_power_w == pytest.approx(2*2e-17*20e9)
    assert after.power_in_band(10e9)==pytest.approx(2*2e-17*10e9)
    assert after.sampled_power_w(g,polarizations=2)==pytest.approx(after.total_power_w,rel=5e-3)
    assert after.osnr(.001,reference_bandwidth_hz=12.5e9)==pytest.approx(.001/(2*2e-17*12.5e9))


def test_rectangular_ase_outside_electrical_nyquist_no_alias():
    g=grid(fs=64e9,n=4096)
    n=OpticalNoise(1e-17,5e12)
    of=OpticalFilter(400e9,response='rectangular')
    a=of.filter_noise(n)
    assert a.total_power_w==pytest.approx(2*1e-17*400e9)
    assert a.sampled_power_w(g,polarizations=2)==pytest.approx(2*1e-17*64e9)
    noise=a.sample(g,seed=42)
    assert isinstance(noise,OpticalSignal)
    assert noise.average_power==pytest.approx(1e-17*64e9,rel=.06)


def test_gaussian_ase_integrated_analytic():
    b=20e9
    psd=2e-17
    a=OpticalFilter(b,response='gaussian').filter_noise(OpticalNoise(psd,5e12))
    # Integral of exp(-4 ln(2) f^2 / B^2): B*sqrt(pi)/(2 sqrt(ln 2))
    expected=2*psd*b*math.sqrt(math.pi)/(2*math.sqrt(math.log(2)))
    assert a.total_power_w==pytest.approx(expected,rel=1e-5)


def test_cascaded_gaussian_spectrum_narrows():
    n=OpticalNoise(3e-17,5e12)
    of=OpticalFilter(24e9,response='gaussian')
    a=of.filter_noise(n)
    b=of.filter_noise(a)
    assert b.total_power_w/a.total_power_w == pytest.approx(1/math.sqrt(2),rel=.002)
    assert a.psd_per_pol([0.0])[0] == pytest.approx(n.psd_per_pol_w_per_hz)


def test_filter_shot_ase_reduces_with_broad_optical_band_but_lo_ase_stays():
    g=grid(fs=128e9,n=4096)
    lo=field(.01,g)
    s=field(1e-6,g)
    n=OpticalNoise(2e-17,5e12)
    analyzer=NoiseBudgetAnalyzer(
        receiver_noise=ReceiverNoise(shot_noise=True,thermal_noise_density_a_per_sqrt_hz=1e-11),
        lpf=ElectricalLowPassFilter(5e9)
    )
    broad=analyzer.analyze(s,lo,optical_noise=OpticalFilter(200e9,response='rectangular').filter_noise(n))
    wide=analyzer.analyze(s,lo,optical_noise=OpticalFilter(1e12,response='rectangular').filter_noise(n))
    assert broad.lo_ase_variance_a2 == pytest.approx(wide.lo_ase_variance_a2,rel=1e-12)
    assert wide.shot_ase_variance_a2 / broad.shot_ase_variance_a2 == pytest.approx(5,rel=1e-12)
    assert broad.thermal_variance_a2 == pytest.approx(wide.thermal_variance_a2)


def test_optical_band_suppresses_lo_ase_when_narrower_than_electrical_filter():
    g=grid(fs=128e9,n=4096)
    s=field(1e-6,g); lo=field(.01,g)
    n=OpticalNoise(1e-17,5e12)
    analyzer=NoiseBudgetAnalyzer(lpf=ElectricalLowPassFilter(15e9))
    a=analyzer.analyze(s,lo,optical_noise=OpticalFilter(5e9,response='rectangular').filter_noise(n))
    b=analyzer.analyze(s,lo,optical_noise=OpticalFilter(60e9,response='rectangular').filter_noise(n))
    assert a.lo_ase_variance_a2 < b.lo_ase_variance_a2 / 4


def test_ase_resolved_and_unresolved_band_consistency():
    g1=grid(fs=64e9,n=4096)
    g2=grid(fs=128e9,n=8192)
    n=OpticalFilter(700e9,response='gaussian').filter_noise(OpticalNoise(2e-17,5e12))
    a1=NoiseBudgetAnalyzer(lpf=ElectricalLowPassFilter(9e9))
    p1=a1.analyze(field(1e-6,g1),field(.01,g1),optical_noise=n)
    p2=a1.analyze(field(1e-6,g2),field(.01,g2),optical_noise=n)
    assert p1.shot_ase_variance_a2 == pytest.approx(p2.shot_ase_variance_a2,rel=2e-3)
    assert p1.lo_ase_variance_a2 == pytest.approx(p2.lo_ase_variance_a2,rel=2e-3)


def test_cascade_edfa_filter_edfa_adds_new_unfiltered_ase():
    g=grid()
    amp=EDFA(gain_db=16,noise_figure_db=5)
    first=amp.amplify(field(1e-6,g))
    f=OpticalFilter(20e9,response='rectangular')
    filtered=f.filter(first.signal,noise=first.noise)
    second=amp.amplify(filtered.signal,noise=filtered.noise)
    assert isinstance(second.noise,SpectralOpticalNoise)
    assert second.noise.total_power_w > amp.ase_spectrum(g).total_power_w
    off=second.noise.psd_per_pol([200e9])[0]
    assert off == pytest.approx(amp.ase_spectrum(g).psd_per_pol_w_per_hz)
    assert second.noise.osnr(second.signal.average_power)>0


def test_fiber_passive_loss_preserves_filtered_spectrum_shape():
    g=grid()
    n=OpticalFilter(10e9,response='gaussian').filter_noise(OpticalNoise(2e-17,5e12))
    s=field(1e-4,g)
    out=FiberSpan(80).propagate(s,noise=n)
    assert isinstance(out.noise,SpectralOpticalNoise)
    assert out.noise.total_power_w == pytest.approx(n.total_power_w*10**(-1.6),rel=1e-12)
    assert out.signal.average_power == pytest.approx(s.average_power*10**(-1.6))


def test_monte_carlo_filtered_lo_ase_matches_analytic():
    g=grid(fs=128e9,n=16384)
    lo=field(.01,g)
    signal=field(.0001,g)
    n=OpticalFilter(17e9,response='supergaussian',order=3).filter_noise(OpticalNoise(3e-17,5e12))
    analyzer=NoiseBudgetAnalyzer(lpf=ElectricalLowPassFilter(9e9),receiver_noise=ReceiverNoise(shot_noise=False))
    theory=analyzer.analyze(signal,lo,optical_noise=n)
    i,q=analyzer.sample_voltages(signal,lo,optical_noise=n,seed=123)
    assert np.var(i.samples)==pytest.approx(theory.lo_ase_variance_a2,rel=.08)
    assert np.var(q.samples)==pytest.approx(theory.lo_ase_variance_a2,rel=.08)


def test_optical_filter_output_materialize_once():
    g=grid()
    n=OpticalNoise(2e-17,5e12)
    out=OpticalFilter(50e9).filter(field(.001,g),noise=n)
    assert isinstance(out.noise,SpectralOpticalNoise)
    v=out.materialize(seed=10)
    assert isinstance(v,OpticalSignal)
    assert v.grid is g
    assert np.array_equal(v.samples,out.materialize(seed=10).samples)
    assert not np.array_equal(v.samples,out.materialize(seed=11).samples)


@pytest.mark.parametrize('args', [
    {'bandwidth_hz':0}, {'bandwidth_hz':-1}, {'bandwidth_hz':1,'response':'wrong'},
    {'bandwidth_hz':1,'insertion_loss_db':-2}, {'bandwidth_hz':1,'order':0},
    {'bandwidth_hz':1,'response':'supergaussian','order':1},
    {'bandwidth_hz':1,'center_offset_hz':float('nan')},
])
def test_invalid_filter(args):
    with pytest.raises((ValueError,TypeError)):
        OpticalFilter(**args)


def test_filter_then_sample_matches_sample_then_filter_with_same_seed():
    g = grid(fs=128e9, n=8192)
    unfiltered = OpticalNoise(2e-17, 5e12)
    optical_filter = OpticalFilter(25e9, response='supergaussian', order=3)
    direct = optical_filter.filter_noise(unfiltered).sample(g, seed=2026)
    via_field = optical_filter.filter_signal(unfiltered.sample(g, seed=2026))
    assert np.allclose(direct.samples, via_field.samples, rtol=1e-12, atol=1e-14)


def test_insertion_loss_transforms_both_mean_ase_and_beating():
    g=grid(fs=128e9,n=4096)
    n=OpticalNoise(2e-17,5e12)
    a=OpticalFilter(60e9, response='gaussian', insertion_loss_db=0).filter_noise(n)
    b=OpticalFilter(60e9, response='gaussian', insertion_loss_db=3).filter_noise(n)
    scale=10**(-.3)
    assert b.total_power_w/a.total_power_w==pytest.approx(scale,rel=1e-12)
    x=a.coherent_current_variance(g,lo_power_w=.01)
    y=b.coherent_current_variance(g,lo_power_w=.01)
    assert y/x==pytest.approx(scale,rel=1e-12)


def test_dual_polarization_ase_power_and_independence():
    g=grid(fs=128e9,n=8192)
    n=OpticalFilter(40e9,response='rectangular').filter_noise(OpticalNoise(3e-17,5e12))
    j=n.sample(g,polarization='dual',seed=11)
    assert isinstance(j,JonesOpticalSignal)
    assert j.average_power==pytest.approx(n.sampled_power_w(g,polarizations=2),rel=.06)
    cross=np.mean(j.x.samples*np.conj(j.y.samples))
    assert abs(cross)<0.07*n.sampled_power_w(g,polarizations=1)


def test_optical_filter_monte_carlo_shot_budget_from_unresolved_ase():
    g=grid(fs=128e9,n=8192)
    # Most ASE is far outside Nyquist. It must remain in shot budget.
    n=OpticalFilter(1e12,response='rectangular').filter_noise(OpticalNoise(2e-17,5e12))
    assert n.total_power_w > 5*n.sampled_power_w(g,polarizations=2)
    analyzer=NoiseBudgetAnalyzer(lpf=ElectricalLowPassFilter(10e9))
    b=analyzer.analyze(field(1e-6,g),field(.01,g),optical_noise=n)
    assert b.optical_ase_power_w==pytest.approx(n.total_power_w)
    assert b.shot_ase_variance_a2>0
