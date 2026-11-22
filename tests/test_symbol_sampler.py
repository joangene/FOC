"""Ideal-reference symbol extraction: grid, timing, units and receiver integration."""
import numpy as np
import pytest

from foc import (SimulationGrid, SymbolSignal, SampledSymbols, ElectricalSignal,
                 SymbolSampler, ConstellationAnalyzer, PulseShaper,
                 Transmitter, BitGenerator, DigitalScaler, IQModulator,
                 Laser, CoherentFrontend, TIA, ADC)


def pair(grid, z, unit='V'):
    return (ElectricalSignal(np.asarray(z).real, grid, unit),
            ElectricalSignal(np.asarray(z).imag, grid, unit))


def test_integer_samples_exact_with_timestamps_and_units():
    grid = SimulationGrid(64e9, 1024)
    z = np.sin(2*np.pi*9*np.arange(grid.N)/grid.N) + 1j*np.cos(2*np.pi*13*np.arange(grid.N)/grid.N)
    result = SymbolSampler(8e9).sample(*pair(grid,z,'V'))
    assert isinstance(result, SampledSymbols)
    assert result.unit=='V' and result.symbol_rate==8e9
    assert len(result.samples)==128
    np.testing.assert_array_equal(result.samples,z[::8])
    np.testing.assert_allclose(result.times_s, np.arange(128)/8e9,rtol=0,atol=1e-25)
    assert not result.samples.flags.writeable and not result.times_s.flags.writeable


def test_phase_halfway_between_adjacent_symbols_on_time_rc():
    grid=SimulationGrid(fs=64e9,N=256)
    Rs=8e9
    constellation=np.array([1+1j,-1+1j,-1-1j,1-1j]*8)
    shaped=PulseShaper(grid,pulse='time_rc',roll_off=.5,boundary='periodic').shape(
        SymbolSignal(constellation,Rs))
    center=SymbolSampler(Rs,0).sample(*shaped)
    midpoint=SymbolSampler(Rs,.5).sample(*shaped)
    np.testing.assert_allclose(center.samples,constellation,rtol=0,atol=1e-13)
    np.testing.assert_allclose(midpoint.samples,
                               (constellation+np.roll(constellation,-1))/2,
                               rtol=0,atol=1e-13)
    assert center.unit == midpoint.unit == 'normalized'


def test_fractional_samples_per_symbol_smooth_waveform_interpolation():
    grid=SimulationGrid(fs=100.0,N=4096)
    t=grid.t
    z=.7*np.sin(2*np.pi*2*t)+1j*.4*np.cos(2*np.pi*1.2*t)
    sampler=SymbolSampler(13.0,sampling_phase=.3)
    out=sampler.sample(*pair(grid,z,unit='A'),max_symbols=180)
    exact=.7*np.sin(2*np.pi*2*out.times_s)+1j*.4*np.cos(2*np.pi*1.2*out.times_s)
    assert out.unit=='A' and len(out.samples)==180
    assert np.max(np.abs(out.samples[3:-3]-exact[3:-3])) < 3e-5
    np.testing.assert_allclose(out.times_s,(np.arange(180)+.3)/13,atol=1e-15)


def test_samples_match_constellation_instrument_and_no_double_interpolation():
    grid=SimulationGrid(128e9,2048)
    z=np.sin(grid.t*2*np.pi*3e9)+1j*np.cos(grid.t*2*np.pi*4e9)
    I,Q=pair(grid,z)
    sampler=SymbolSampler(23e9,sampling_phase=.27)
    measured=sampler.sample(I,Q,max_symbols=64)
    analyzer=ConstellationAnalyzer()
    reference=analyzer.measure_iq(I,Q,symbol_rate=23e9,sampling_phase=.27,max_symbols=64)
    np.testing.assert_array_equal(reference.samples,measured.samples)
    np.testing.assert_array_equal(reference.times_s,measured.times_s)
    observed=analyzer.measure(measured)
    assert observed.unit=='V' and observed.source=='electrical'
    np.testing.assert_array_equal(observed.samples,measured.samples)
    np.testing.assert_array_equal(observed.times_s,measured.times_s)
    assert len(analyzer.measure(measured,max_symbols=8).samples)==8
    with pytest.raises(ValueError,match='conflicts'):
        analyzer.measure(measured,symbol_rate=20e9)
    with pytest.raises(ValueError,match='already applied'):
        analyzer.measure(measured,sampling_phase=.5)


def test_known_transmitter_to_adc_to_symbol_sampler_physical_amplitudes():
    grid=SimulationGrid(256e9,8192)
    Rs=32e9
    tx=Transmitter(grid,M=16,symbol_rate=Rs,
                   bit_generator=BitGenerator(seed=2026),
                   digital_scaler=DigitalScaler(mode='fixed',gain=1.0),
                   iq_modulator=IQModulator(vpi=3.2,extinction_ratio_db=None),
                   predistortion=True)
    trace=tx.transmit(return_trace=True)
    i,q=CoherentFrontend(.8).detect(trace.optical,Laser(power_dbm=10).emit(grid))
    v_i,v_q=(TIA(500).amplify(i),TIA(500).amplify(q))
    adc=ADC()
    result=SymbolSampler(Rs).sample(adc.convert(v_i),adc.convert(v_q))
    voltage_gain=500*.8*(np.sqrt(1e-3)/2)*np.sqrt(1e-2)
    assert len(result.samples)==len(trace.symbols.symbols)
    assert result.unit=='V'
    np.testing.assert_allclose(result.samples,voltage_gain*trace.symbols.symbols,rtol=0,atol=2e-13)
    assert voltage_gain==pytest.approx(.6324555320)


def test_no_implicit_normalization_and_no_phase_compensation():
    grid=SimulationGrid(128e9,512)
    z=(.5+.2j)*np.ones(grid.N)
    out=SymbolSampler(16e9).sample(*pair(grid,z,'A'))
    np.testing.assert_array_equal(out.samples,np.full(64,.5+.2j))
    assert out.unit=='A'


@pytest.mark.parametrize('bad',[0,-1,np.inf,-np.inf,np.nan,True,None,'32e9',1+1j])
def test_invalid_symbol_rate(bad):
    with pytest.raises((TypeError,ValueError)):
        SymbolSampler(bad)


@pytest.mark.parametrize('bad',[-1,-.01,1,1.01,np.inf,np.nan,True,None,'0',1j])
def test_invalid_phase(bad):
    with pytest.raises((TypeError,ValueError)):
        SymbolSampler(16e9,bad)


def test_invalid_iq_branches_and_max_symbols():
    grid=SimulationGrid(256e9,1024)
    other=SimulationGrid(128e9,1024)
    z=np.ones(1024)
    voltage=ElectricalSignal(z,grid,'V')
    amp=ElectricalSignal(z,grid,'A')
    other_grid=ElectricalSignal(z,other,'V')
    sample=SymbolSampler(32e9)
    with pytest.raises(TypeError): sample.sample(z,z)
    with pytest.raises(ValueError,match='SimulationGrid'): sample.sample(voltage,other_grid)
    with pytest.raises(ValueError,match='units'): sample.sample(voltage,amp)
    with pytest.raises(ValueError,match='smaller'): SymbolSampler(256e9).sample(voltage,voltage)
    with pytest.raises(ValueError,match='smaller'): SymbolSampler(512e9).sample(voltage,voltage)
    for bad in (0,-1,1.4,True,'2'):
        with pytest.raises((TypeError,ValueError)):
            sample.sample(voltage,voltage,max_symbols=bad)
    with pytest.raises(ValueError,match='No symbol-center samples'):
        SymbolSampler(16e9,.999).sample(*pair(SimulationGrid(16.1e9,2),[1,1]))


def test_sampled_symbol_container_validation():
    for kwargs in (
        {'samples':[1,2],'symbol_rate':4,'times_s':[0]},
        {'samples':[1,2],'symbol_rate':4,'times_s':[0,0]},
        {'samples':[1,2],'symbol_rate':4,'times_s':[-1,1]},
        {'samples':[1,2],'symbol_rate':0,'times_s':[0,1]},
        {'samples':[1,2],'symbol_rate':4,'times_s':[0,1],'unit':'W'},
    ):
        with pytest.raises((TypeError,ValueError)):
            SampledSymbols(**kwargs)
