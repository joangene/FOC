"""Independent tests for custom QAM thresholds and genie-aided optimization."""
import math
import numpy as np
import pytest

from foc import (
    BERAnalyzer, BitGenerator, BitSignal, CDCompensator, ChromaticDispersion,
    CoherentFrontend, DecisionOptimizer, ElectricalSignal, Laser, MatchedFilter,
    OpticalSignal, PulseShaper, QAMMapper, SampledSymbols, SimulationGrid,
    SymbolSampler,
)


def observed(z, Rs):
    return SampledSymbols(np.asarray(z, complex), Rs,
                          np.arange(len(z))/Rs, unit='normalized')


def test_default_thresholds_reproduce_original_outputs():
    Rs = 10e9
    rng = np.random.default_rng(11)
    mapper = QAMMapper(16, Rs)
    bits = BitSignal(rng.integers(0, 2, 2048 * 4, dtype=np.uint8))
    z = mapper.map(bits).symbols + 0.18 * (rng.normal(size=2048) + 1j*rng.normal(size=2048))
    a = BERAnalyzer(16, Rs)
    s = observed(z, Rs)
    args = dict(noiseless=s, transmitted_bits=bits, variance_i=0.04, variance_q=0.04)
    assert a.semi_analytical(**args).ber == pytest.approx(a.semi_analytical(
        **args, thresholds_i=[-2/3, 0, 2/3], thresholds_q=[-2/3, 0, 2/3]).ber, abs=1e-14)
    assert a.monte_carlo(received=s, transmitted_bits=bits).ber == a.monte_carlo(
        received=s, transmitted_bits=bits,
        thresholds_i=[-2/3, 0, 2/3], thresholds_q=[-2/3, 0, 2/3]).ber


def test_custom_thresholds_match_direct_gray_decisions_with_zero_noise():
    Rs = 15e9
    bits = BitSignal(np.tile([[0,0,0,0], [0,1,1,1], [1,1,1,0], [1,0,0,1]], (200,1)).ravel().astype(np.uint8))
    z = QAMMapper(16, Rs).map(bits).symbols
    rx = observed(0.79*z.real + 1j*1.15*z.imag, Rs)
    a = BERAnalyzer(16, Rs)
    boundaries_i = [-0.5, 0, 0.5]
    boundaries_q = [-0.8, 0, 0.8]
    semi = a.semi_analytical(noiseless=rx, transmitted_bits=bits,
                             variance_i=0, variance_q=0,
                             thresholds_i=boundaries_i, thresholds_q=boundaries_q)
    mc = a.monte_carlo(received=rx, transmitted_bits=bits,
                       thresholds_i=boundaries_i, thresholds_q=boundaries_q)
    assert semi.ber == mc.ber


def test_custom_thresholds_shift_optimum_for_known_channel_gain():
    Rs = 20e9
    rng=np.random.default_rng(124)
    bits=BitSignal(rng.integers(0, 2, 3000*4, dtype=np.uint8))
    z=QAMMapper(16,Rs).map(bits).symbols
    r=observed(0.72*z.real + 1j*1.15*z.imag,Rs)
    d=DecisionOptimizer(Rs)
    result=d.optimize(
        phases=[0], thresholds=np.linspace(0.40,0.90,26),
        sample_at=lambda phase:r,
        noise_variance_at=lambda phase:(0.025, 0.025), transmitted_bits=bits)
    assert abs(result.threshold_i-0.72*2/3) < 0.041
    assert abs(result.threshold_q-1.15*2/3) < 0.041
    assert result.ber < result.ber_nominal[0]


def test_thresholds_validate_shape_order_and_finiteness():
    Rs=12e9
    bits=BitSignal(np.array([0,0,0,0],np.uint8))
    z=observed([-1-1j],Rs)
    a=BERAnalyzer(16,Rs)
    for bad in ([0,0,1], [-1,1], [np.nan, 0,1], 'abc', [0,1,np.inf]):
        with pytest.raises(ValueError):
            a.semi_analytical(noiseless=z,transmitted_bits=bits,
                              variance_i=0.1,variance_q=0.1,thresholds_i=bad)
        with pytest.raises(ValueError):
            a.monte_carlo(received=z,transmitted_bits=bits,thresholds_q=bad)


def test_optimizer_validates_search_grids():
    d=DecisionOptimizer(10e9)
    bits=BitSignal(np.array([0,0,0,0],np.uint8))
    callbacks=dict(sample_at=lambda phase:observed([-1-1j],10e9),
                   noise_variance_at=lambda phase:(0.01,0.01),transmitted_bits=bits)
    for phases, thresholds in [([-0.1],[0.5]), ([1.0],[0.5]), ([.3,.2],[0.5]),
                               ([0.0],[0]), ([0],[0.7,0.3]), ([0],[float('nan')])]:
        with pytest.raises(ValueError):
            d.optimize(phases=phases,thresholds=thresholds,**callbacks)


def test_optimize_16qam_isi_from_chromatic_dispersion():
    """A short Savory FIR leaves true optical-CD ISI that moves PAM4 boundaries."""
    Rs, sps, N = 32e9, 4, 2**13
    fs=Rs*sps
    L_km,beta2=80.0,-21.7
    grid=SimulationGrid(fs=fs,N=N)
    mapper=QAMMapper(16,Rs)
    bits=BitGenerator(seed=99).generate(N//sps*4)
    symbols=mapper.map(bits)
    pi,pq=PulseShaper(grid,pulse='rrc',roll_off=0.2,
                      span_symbols=12,boundary='periodic').shape(symbols)
    field=pi.samples+1j*pq.samples
    scale=np.sqrt(1e-3/np.mean(np.abs(field)**2))
    tx=OpticalSignal(field*scale,grid)
    rx=ChromaticDispersion(L_km,beta2).propagate(tx)
    lo=Laser(power_dbm=10,linewidth_hz=0).emit(grid)
    front=CoherentFrontend(responsivity=1.)
    i,q=front.detect(rx,lo)
    gain=scale*np.sqrt(.01)
    fir=CDCompensator(L_km,beta2,n_taps=31)
    ii,qq=fir.compensate(ElectricalSignal(i.samples/gain,grid,unit='normalized'),
                         ElectricalSignal(q.samples/gain,grid,unit='normalized'))
    mf=MatchedFilter(Rs,roll_off=.2,span_symbols=12)
    ii,qq=mf.filter(ii,qq)
    h=np.convolve(fir.taps(grid),mf.taps(grid))
    noise_sigma=.24
    indices=np.arange(80,N//sps-81)
    refs=BitSignal(bits.bits.reshape(-1,4)[indices].ravel(),bit_rate=4*Rs)

    def var(phase):
        u=(phase*fs/Rs)%1
        w=np.array([-.5*(u**3-2*u*u+u),1-2.5*u*u+1.5*u**3,
                    .5*u+2*u*u-1.5*u**3,.5*(u**3-u*u)])
        k=np.arange(-3,len(h)+3)
        hh=np.zeros(len(k),complex)
        for off,weight in zip([-1,0,1,2],w):
            j=k+off
            valid=(j>=0)&(j<len(h))
            hh[valid]+=weight*h[j[valid]]
        v=noise_sigma**2*np.sum(np.abs(hh)**2)
        return float(v),float(v)

    def sample(phase):
        s=SymbolSampler(Rs,sampling_phase=phase).sample(ii,qq,max_symbols=N//sps-1)
        return SampledSymbols(s.samples[indices],Rs,s.times_s[indices],unit='normalized')

    opt=DecisionOptimizer(Rs).optimize(
        phases=[0,.125,.25],thresholds=np.linspace(.43,.70,10),
        sample_at=sample,noise_variance_at=var,transmitted_bits=refs)
    assert opt.sampling_phase == 0
    assert 0.43 <= opt.threshold_i <= .58
    assert 0.43 <= opt.threshold_q <= .58
    assert opt.ber < opt.ber_nominal[0] - .008
    assert opt.ber < opt.ber_nominal[-1] - .025
