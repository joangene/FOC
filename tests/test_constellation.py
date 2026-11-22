"""Contract tests for the ideal-reference constellation instrument."""
import numpy as np
import pytest

from foc import (SimulationGrid, SymbolSignal, ElectricalSignal,
    OpticalSignal, ConstellationAnalyzer, ConstellationResult, Laser,
    Transmitter, DigitalScaler, PulseShaper, BitGenerator)


def grid():
    return SimulationGrid(fs=256e9,N=8192)


def test_discrete_symbols_are_not_rescaled_and_metadata_preserved():
    a=ConstellationAnalyzer()
    signal=SymbolSignal(np.array([-1+1j,1-1j,1/3-1j/3]), 32e9)
    result=a.measure(signal,reference=signal)
    assert np.array_equal(result.samples,signal.symbols)
    assert np.array_equal(result.reference,signal.symbols)
    np.testing.assert_allclose(result.times_s,[0,1/32e9,2/32e9])
    assert result.source=='symbols' and result.unit=='normalized'


def test_integer_sample_points_both_electrical_units():
    g=grid()
    x=np.sin(2*np.pi*2e9*g.t)
    y=np.cos(2*np.pi*1e9*g.t)
    for unit in ('normalized','V'):
        I=ElectricalSignal(x,g,unit)
        Q=ElectricalSignal(y,g,unit)
        r=ConstellationAnalyzer().measure_iq(I,Q,symbol_rate=32e9)
        np.testing.assert_allclose(r.samples, (x+1j*y)[::8],atol=1e-14)
        assert r.unit==unit
        assert len(r.samples)==1024


def test_fractional_6point4_sps_local_cubic_accuracy():
    g=grid()
    freq=2e9
    sig=ElectricalSignal(np.sin(2*np.pi*freq*g.t),g)
    result=ConstellationAnalyzer().measure_iq(sig,sig,symbol_rate=40e9)
    expected=np.sin(2*np.pi*freq*result.times_s)*(1+1j)
    assert len(result.samples)==1280
    assert np.max(np.abs(result.samples-expected))<1e-5
    assert result.times_s[-1]*g.fs==pytest.approx(8185.6)


def test_electrical_phase_parameter_changes_sampling_in_ui():
    g=grid()
    i=ElectricalSignal(np.cos(2*np.pi*32e9*g.t),g)
    q=ElectricalSignal(np.zeros(g.N),g)
    a=ConstellationAnalyzer()
    r0=a.measure_iq(i,q,symbol_rate=32e9)
    rquarter=a.measure_iq(i,q,symbol_rate=32e9,sampling_phase=0.25)
    assert abs(r0.samples[50].real-1)<1e-13
    assert abs(rquarter.samples[50].real)<1e-13
    assert rquarter.times_s[0]==pytest.approx(.25/32e9)


def test_optical_carrier_removed_before_interpolation():
    g=grid()
    rate=40e9
    foff=60e9
    amp=0.023
    phase=0.35
    slow=np.exp(1j*2*np.pi*2e9*g.t)
    optical=OpticalSignal(amp*slow*np.exp(1j*(2*np.pi*foff*g.t+phase)),g)
    a=ConstellationAnalyzer()
    r=a.measure(optical,symbol_rate=rate,frequency_offset_hz=foff,
                phase_offset_rad=phase)
    expected=amp*np.exp(1j*2*np.pi*2e9*r.times_s)
    assert np.max(np.abs(r.samples-expected))<5e-7
    assert r.unit=='sqrt(W)'
    rwrong=a.measure(optical,symbol_rate=rate)
    assert np.std(np.angle(rwrong.samples))>.5


def test_laser_constant_optical_amplitude_physical_units():
    g=grid()
    source=Laser(power_dbm=0,frequency_offset_hz=32e9,initial_phase_rad=.2).emit(g)
    r=ConstellationAnalyzer().measure(source,symbol_rate=40e9,
        frequency_offset_hz=32e9,phase_offset_rad=.2)
    np.testing.assert_allclose(r.samples,np.sqrt(1e-3),atol=1e-12)


def test_optical_whole_transmitter_at_fractional_sps():
    g=grid()
    tx=Transmitter(g,M=16,symbol_rate=40e9,
          bit_generator=BitGenerator(seed=5),
          pulse_shaper=PulseShaper(g,pulse='time_rc',roll_off=.5,boundary='periodic'),
          digital_scaler=DigitalScaler(mode='fixed',gain=1.0),
          laser=Laser(power_dbm=0,frequency_offset_hz=20e9))
    trace=tx.transmit(return_trace=True)
    r=ConstellationAnalyzer().measure(trace.optical,symbol_rate=40e9,
         frequency_offset_hz=20e9,reference=trace.symbols)
    expected=trace.symbols.symbols*np.sqrt(1e-3)/2
    # Cubic interpolation near fractional symbol centers is not a perfect
    # analog reconstruction; error is small relative to the QAM scale.
    assert np.max(np.abs(r.samples-expected))<0.0006
    assert len(r.samples)==1280


def test_max_symbols_prefix_and_reference_validation():
    g=grid()
    x=ElectricalSignal(np.zeros(g.N),g)
    refs=SymbolSignal(np.arange(1024,dtype=complex),32e9)
    r=ConstellationAnalyzer().measure_iq(x,x,symbol_rate=32e9,
        max_symbols=10,reference=refs)
    assert len(r.samples)==10
    np.testing.assert_array_equal(r.reference,np.arange(10))
    with pytest.raises(ValueError,match='fewer'):
        ConstellationAnalyzer().measure_iq(x,x,symbol_rate=32e9,reference=np.ones(5))
    with pytest.raises(ValueError,match='reference SymbolSignal'):
        ConstellationAnalyzer().measure_iq(x,x,symbol_rate=32e9,
            reference=SymbolSignal(np.ones(1024),40e9))


def test_immutable_result_and_plot_is_noninvasive():
    import matplotlib.pyplot as plt
    r=ConstellationAnalyzer().measure(SymbolSignal(np.array([1+1j,-1-1j]),32e9),
                                       reference=np.array([1+1j,-1-1j]))
    assert not r.samples.flags.writeable
    assert not r.times_s.flags.writeable
    assert not r.reference.flags.writeable
    with pytest.raises(ValueError):
        r.samples[0]=3
    axes=r.plot(reference_scale=2,display_gain=.5,title='Example')
    assert len(axes.collections)==2
    plt.close(axes.figure)
    np.testing.assert_array_equal(r.samples,[1+1j,-1-1j])


@pytest.mark.parametrize('sample_phase',[-.1,1,1.1,np.nan,True])
def test_invalid_sample_phase(sample_phase):
    g=grid()
    x=ElectricalSignal(np.ones(g.N),g)
    with pytest.raises((ValueError,TypeError)):
        ConstellationAnalyzer().measure_iq(x,x,symbol_rate=32e9,sampling_phase=sample_phase)


@pytest.mark.parametrize('rate',[0,-1,np.nan,float('inf'),True,512e9])
def test_invalid_rate(rate):
    g=grid()
    x=ElectricalSignal(np.ones(g.N),g)
    with pytest.raises((ValueError,TypeError)):
        ConstellationAnalyzer().measure_iq(x,x,symbol_rate=rate)


@pytest.mark.parametrize('count',[0,-1,2.5,True])
def test_invalid_max_symbols(count):
    g=grid()
    x=ElectricalSignal(np.ones(g.N),g)
    with pytest.raises((ValueError,TypeError)):
        ConstellationAnalyzer().measure_iq(x,x,symbol_rate=32e9,max_symbols=count)


def test_iq_mismatched_units_grids_and_wrong_type():
    g=grid()
    a=ElectricalSignal(np.zeros(g.N),g)
    b=ElectricalSignal(np.zeros(g.N),g,'V')
    g2=SimulationGrid(fs=512e9,N=8192)
    c=ElectricalSignal(np.zeros(g2.N),g2)
    inst=ConstellationAnalyzer()
    with pytest.raises(ValueError,match='units'):
        inst.measure_iq(a,b,symbol_rate=32e9)
    with pytest.raises(ValueError,match='SimulationGrid'):
        inst.measure_iq(a,c,symbol_rate=32e9)
    with pytest.raises(TypeError):
        inst.measure(a)
    with pytest.raises(TypeError):
        inst.measure_iq(a,np.zeros(g.N),symbol_rate=32e9)


def test_symbol_input_rejects_waveform_reference_parameters():
    x=SymbolSignal(np.array([1+1j]),32e9)
    inst=ConstellationAnalyzer()
    with pytest.raises(ValueError):
        inst.measure(x,frequency_offset_hz=20e9)
    with pytest.raises(ValueError):
        inst.measure(x,sampling_phase=.5)
    with pytest.raises(ValueError):
        inst.measure(x,symbol_rate=40e9)


def test_invalid_optical_frequency_and_time_record_too_short():
    g=grid()
    optical=OpticalSignal(np.ones(g.N),g)
    with pytest.raises(ValueError):
        ConstellationAnalyzer().measure(optical,symbol_rate=32e9,frequency_offset_hz=128e9)
    with pytest.raises(ValueError):
        ConstellationAnalyzer().measure(optical,symbol_rate=.01,
                                       sampling_phase=.99)


def test_invalid_plot_parameters():
    import matplotlib.pyplot as plt
    r=ConstellationAnalyzer().measure(SymbolSignal(np.array([1j]),32e9))
    for kwargs in (dict(display_gain=0),dict(reference_scale=float('nan')),
                   dict(point_size=-1),dict(reference=[1j,2j])):
        with pytest.raises((ValueError,TypeError)):
            r.plot(**kwargs)
    plt.close('all')
