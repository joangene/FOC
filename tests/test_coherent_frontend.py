"""Physical and numerical contract of the noiseless balanced coherent front end."""
import numpy as np
import pytest

from foc import (SimulationGrid, ElectricalSignal, OpticalSignal, Laser,
                 CoherentFrontend, EyeDiagram, ConstellationAnalyzer,
                 Transmitter, BitGenerator, DigitalScaler, DAC, IQModulator)


def grid(N=1024):
    return SimulationGrid(fs=256e9, N=N)


def optical(g, value):
    return OpticalSignal(np.full(g.N, value, dtype=complex), g)


@pytest.mark.parametrize('bad', [0, -1, np.inf, -np.inf, np.nan])
def test_responsivity_must_be_positive_finite(bad):
    with pytest.raises(ValueError):
        CoherentFrontend(bad)


@pytest.mark.parametrize('bad', [True, False, 1j, '0.8', None])
def test_responsivity_requires_real_scalar(bad):
    with pytest.raises(TypeError):
        CoherentFrontend(bad)


def test_hybrid_sign_phase_and_absolute_current():
    g=grid()
    R=0.75
    p_s=1e-3; p_lo=10e-3
    amp=R*np.sqrt(p_s*p_lo)
    lo=optical(g,np.sqrt(p_lo))
    for phase in (0, np.pi/2, np.pi/4, -np.pi/4, np.pi):
        signal=optical(g,np.sqrt(p_s)*np.exp(1j*phase))
        i,q=CoherentFrontend(R).detect(signal,lo)
        assert i.unit == q.unit == 'A'
        assert i.grid==q.grid==g
        np.testing.assert_allclose(i.samples, amp*np.cos(phase),atol=1e-17)
        np.testing.assert_allclose(q.samples, amp*np.sin(phase),atol=1e-17)


def test_each_balanced_current_is_difference_of_two_hybrid_photocurrents():
    g=grid()
    rng=np.random.default_rng(2)
    E_s=OpticalSignal(rng.normal(size=g.N)*0.01 +1j*rng.normal(size=g.N)*0.01,g)
    E_lo=OpticalSignal(rng.normal(size=g.N)*0.02 +1j*rng.normal(size=g.N)*0.02,g)
    R=0.82
    got_i,got_q=CoherentFrontend(R).detect(E_s,E_lo)
    s=E_s.samples; lo=E_lo.samples
    i_plus=(s+lo)/2; i_minus=(s-lo)/2
    q_plus=(s+1j*lo)/2; q_minus=(s-1j*lo)/2
    np.testing.assert_allclose(got_i.samples,R*(abs(i_plus)**2-abs(i_minus)**2),atol=1e-17)
    np.testing.assert_allclose(got_q.samples,R*(abs(q_plus)**2-abs(q_minus)**2),atol=1e-17)


def test_local_oscillator_power_changes_current_as_square_root():
    g=grid()
    s=optical(g,np.sqrt(1e-3)*np.exp(1j*0.3))
    a=Laser(power_dbm=0).emit(g)
    b=Laser(power_dbm=6.020599913279624).emit(g)
    i0,q0=CoherentFrontend().detect(s,a)
    i1,q1=CoherentFrontend().detect(s,b)
    np.testing.assert_allclose(i1.samples,2*i0.samples,atol=1e-17)
    np.testing.assert_allclose(q1.samples,2*q0.samples,atol=1e-17)


def test_frequency_beat_and_lo_conjugate_phase_convention():
    g=grid()
    sig=Laser(power_dbm=0, frequency_offset_hz=1e9,
              initial_phase_rad=0.2).emit(g)
    lo=Laser(power_dbm=10, frequency_offset_hz=4e9,
             initial_phase_rad=0.7).emit(g)
    i,q=CoherentFrontend(responsivity=0.9).detect(sig,lo)
    amp=0.9*np.sqrt(1e-3*10e-3)
    expected=amp*np.exp(1j*(2*np.pi*(-3e9)*g.t-0.5))
    np.testing.assert_allclose(i.samples+1j*q.samples,expected,rtol=1e-12,atol=1e-17)


def test_laser_phase_noise_in_frontend_is_differential():
    g=grid()
    sig=Laser(power_dbm=0, linewidth_hz=100e3, seed=42).emit(g)
    lo=Laser(power_dbm=10, linewidth_hz=200e3, seed=18).emit(g)
    i,q=CoherentFrontend().detect(sig,lo)
    np.testing.assert_allclose(i.samples+1j*q.samples,sig.samples*np.conj(lo.samples),atol=1e-18)
    np.testing.assert_allclose(i.samples**2+q.samples**2,1e-5,atol=1e-18)


def test_zero_signal_and_zero_lo_are_zero_current():
    g=grid()
    z=optical(g,0j); s=optical(g,0.03+0.02j)
    front=CoherentFrontend()
    for a,b in ((z,s),(s,z),(z,z)):
        i,q=front.detect(a,b)
        assert not np.any(i.samples)
        assert not np.any(q.samples)


def test_reject_type_and_mismatched_grid():
    g=grid()
    h=SimulationGrid(fs=256e9,N=2048)
    front=CoherentFrontend()
    with pytest.raises(TypeError,match='signal'):
        front.detect(np.ones(g.N),optical(g,1))
    with pytest.raises(TypeError,match='lo'):
        front.detect(optical(g,1),1)
    with pytest.raises(ValueError,match='SimulationGrid'):
        front.detect(optical(g,1),optical(h,1))


def test_current_unit_cannot_enter_voltage_input_dac_or_modulator():
    g=grid()
    i,q=CoherentFrontend().detect(optical(g,0.01),optical(g,0.02))
    assert i.unit==q.unit=='A'
    with pytest.raises(ValueError,match='normalized'):
        DAC().convert(i)
    with pytest.raises(ValueError,match="unit='V'"):
        IQModulator(vpi=3.2).modulate(optical(g,0.01),i,q)


def test_instruments_accept_current_signal_and_preserve_units():
    g=grid(N=8192)
    sig=Laser(power_dbm=0).emit(g)
    lo=Laser(power_dbm=10,initial_phase_rad=0.1).emit(g)
    i,q=CoherentFrontend().detect(sig,lo)
    eye=EyeDiagram(max_traces=4).measure_iq(i,q,symbol_rate=32e9)
    constellation=ConstellationAnalyzer().measure_iq(i,q,symbol_rate=32e9)
    assert eye.i.unit==eye.q.unit==constellation.unit=='A'
    np.testing.assert_allclose(constellation.samples, i.samples[::8]+1j*q.samples[::8],atol=1e-16)
    # Ensure the labels say 'photocurrent', not 'normalized'.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ax=eye.i.plot()
    assert ax.get_ylabel()=='Photocurrent (A)'
    plt.close('all')


def test_transmitter_ideal_symbol_spaced_currents_physical_scale():
    g=SimulationGrid(fs=256e9,N=4096)
    tx=Transmitter(g,M=16,symbol_rate=32e9,
                   bit_generator=BitGenerator(seed=20),
                   digital_scaler=DigitalScaler(mode='fixed', gain=1.0),
                   iq_modulator=IQModulator(vpi=3.2))
    trace=tx.transmit(return_trace=True)
    p_lo=10e-3; R=0.85
    lo=Laser(power_dbm=10).emit(g)
    i,q=CoherentFrontend(R).detect(trace.optical,lo)
    k=R*np.sqrt(tx.laser.power_w*p_lo)/2
    n=len(trace.symbols.symbols)
    np.testing.assert_allclose((i.samples+1j*q.samples)[::8][:n],
                                k*trace.symbols.symbols,rtol=1e-11,atol=1e-16)
