"""Contract, numerical, physical-units and plotting tests for the eye instrument."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

from foc import (SimulationGrid, ElectricalSignal, OpticalSignal,
    EyeDiagram, EyeResult, IQEyeResult, PulseShaper, SymbolSignal, Laser)


def grid(N=8192):
    return SimulationGrid(fs=256e9, N=N)


def make_signal(rate=32e9, N=8192, beta=.5):
    g=grid(N)
    n=int(round(rate*g.T))
    rng=np.random.default_rng(101)
    symbols=SymbolSignal(rng.choice([-1.,1.],n).astype(complex),rate)
    i,q=PulseShaper(g,pulse='time_rc',roll_off=beta,boundary='periodic').shape(symbols)
    return g,symbols,i,q


def test_electrical_eye_contract_and_units():
    g,_,i,q=make_signal()
    result=EyeDiagram().measure(i,symbol_rate=32e9)
    assert isinstance(result,EyeResult)
    assert result.source=='electrical' and result.unit=='normalized'
    assert result.traces.shape==(200,129)
    assert result.n_traces==200
    assert result.time_ui[0]==-1 and result.time_ui[-1]==1
    assert result.time_ui[64]==0
    assert np.all(result.traces<=1+1e-12) and np.all(result.traces>=-1-1e-12)
    assert not result.traces.flags.writeable
    assert not result.time_ui.flags.writeable
    assert not result.center_times_s.flags.writeable
    with pytest.raises(ValueError):
        result.traces[0,0]=500
    assert np.all(np.diff(result.center_times_s)>0)
    assert result.center_times_s[0]==pytest.approx(1/32e9)


def test_voltage_eye_does_not_normalize():
    g=grid()
    x=ElectricalSignal(np.full(g.N,2.6),g,'V')
    measured=EyeDiagram(max_traces=5).measure(x,symbol_rate=32e9)
    assert measured.unit=='V'
    np.testing.assert_allclose(measured.traces,2.6,atol=2e-14)


def test_center_samples_match_original_symbol_values_at_integer_sps():
    _,symbols,i,_=make_signal()
    eye=EyeDiagram(max_traces=None).measure(i,symbol_rate=32e9)
    k=np.rint(eye.center_times_s*32e9).astype(int)
    np.testing.assert_allclose(eye.traces[:,64],symbols.symbols[k].real,atol=2e-14)


def test_fractional_samples_per_symbol_40gbaud():
    g,syms,i,q=make_signal(rate=40e9)
    eye=EyeDiagram(points_per_symbol=40,max_traces=None).measure(i,symbol_rate=40e9)
    assert eye.traces.shape[1]==81
    assert len(eye.traces)==len(syms.symbols)-2
    assert eye.center_times_s[-1] <= g.t[-1]-1/40e9+1e-22
    # Time RC samples exactly preserve symbols; Hermite interpolation of
    # the already-discrete analog waveform incurs a small numerical error.
    k=np.rint(eye.center_times_s*40e9).astype(int)
    assert np.max(np.abs(eye.traces[:,40]-syms.symbols[k].real))<.03


def test_sample_phase_offsets_center_and_window():
    g=grid()
    x=np.sin(2*np.pi*32e9*g.t)
    sig=ElectricalSignal(x,g)
    a=EyeDiagram(max_traces=2).measure(sig,symbol_rate=32e9,sampling_phase=0)
    b=EyeDiagram(max_traces=2).measure(sig,symbol_rate=32e9,sampling_phase=.25)
    assert a.center_times_s[0]==pytest.approx(1/32e9)
    assert b.center_times_s[0]==pytest.approx(1.25/32e9)
    assert abs(a.traces[0,64])<1e-12
    assert b.traces[0,64]==pytest.approx(1,abs=1e-12)


def test_iq_returns_two_aligned_non_normalized_eyes():
    g=grid()
    x=np.sin(2*np.pi*3e9*g.t)
    y=2*np.cos(2*np.pi*7e9*g.t)
    i,q=ElectricalSignal(x,g,'V'),ElectricalSignal(y,g,'V')
    pair=EyeDiagram(max_traces=13).measure_iq(i,q,symbol_rate=32e9)
    assert isinstance(pair,IQEyeResult)
    assert pair.i.unit==pair.q.unit=='V'
    np.testing.assert_array_equal(pair.i.time_ui,pair.q.time_ui)
    np.testing.assert_array_equal(pair.i.center_times_s,pair.q.center_times_s)
    assert pair.i.traces.shape==(13,129)
    assert np.max(np.abs(pair.q.traces))>1.5


def test_optical_eye_power_in_watts_and_cw_exact_with_carrier():
    g=grid()
    for freq in (0,20e9,-70e9):
        field=Laser(power_dbm=0,frequency_offset_hz=freq).emit(g)
        eye=EyeDiagram(max_traces=3).measure(field,symbol_rate=40e9)
        assert eye.unit=='W' and eye.source=='optical_power'
        np.testing.assert_allclose(eye.traces,1e-3,atol=5e-18)


def test_optical_power_positive_monotonic_interpolation_and_no_overshoot():
    g=grid()
    samples=np.zeros(g.N,dtype=complex)
    samples[::8]=np.sqrt(1e-3)
    result=EyeDiagram(points_per_symbol=150,max_traces=10).measure(
        OpticalSignal(samples,g),symbol_rate=32e9)
    assert np.all(result.traces>=-1e-18)
    assert result.traces.max()<=1e-3+1e-17
    assert result.traces.min()==pytest.approx(0,abs=1e-17)


def test_40gbaud_optical_qam_eye():
    g,syms,i,q=make_signal(rate=40e9)
    # Optical field amplitude is in sqrt(W); this is a simple intensity
    # modulator illustration, not a nested IQM physical transfer.
    power_field=OpticalSignal(np.sqrt(1e-3)*(i.samples+1)/2,g)
    eye=EyeDiagram(max_traces=10).measure(power_field,symbol_rate=40e9)
    assert eye.traces.shape==(10,129)
    assert eye.traces.min()>=0
    assert eye.traces.max()<=1e-3+1e-15


def test_traces_spread_across_record_and_full_length():
    g=grid()
    x=ElectricalSignal(np.arange(g.N,dtype=float),g)
    limited=EyeDiagram(max_traces=8).measure(x,symbol_rate=32e9)
    all_eyes=EyeDiagram(max_traces=None).measure(x,symbol_rate=32e9)
    assert all_eyes.n_traces==1022
    assert limited.n_traces==8
    assert limited.center_times_s[0]==all_eyes.center_times_s[0]
    assert limited.center_times_s[-1]==all_eyes.center_times_s[-1]
    assert limited.traces[0,64]==pytest.approx(8)
    assert limited.traces[-1,64]==pytest.approx(8176)


@pytest.mark.parametrize('kwargs',[{'span_symbols':0},{'span_symbols':2.5},
 {'span_symbols':True},{'points_per_symbol':1},{'points_per_symbol':3.2},
 {'max_traces':0},{'max_traces':False},{'max_traces':3.2}])
def test_invalid_constructor_arguments(kwargs):
    with pytest.raises((TypeError,ValueError)):
        EyeDiagram(**kwargs)


@pytest.mark.parametrize('rate',[0,-1,float('nan'),float('inf'),True,512e9])
def test_invalid_symbol_rate(rate):
    g=grid()
    x=ElectricalSignal(np.ones(g.N),g)
    with pytest.raises((TypeError,ValueError)):
        EyeDiagram().measure(x,symbol_rate=rate)


@pytest.mark.parametrize('phase',[-.01,1,np.nan,float('inf'),True])
def test_invalid_phase(phase):
    g=grid()
    x=ElectricalSignal(np.ones(g.N),g)
    with pytest.raises((TypeError,ValueError)):
        EyeDiagram().measure(x,symbol_rate=32e9,sampling_phase=phase)


def test_not_enough_samples_for_complete_eye():
    g=grid(N=16)
    sig=ElectricalSignal(np.ones(g.N),g)
    with pytest.raises(ValueError,match='Not enough samples'):
        EyeDiagram(span_symbols=4).measure(sig,symbol_rate=32e9)


def test_wrong_types_or_iq_grid_unit_mismatch():
    g=grid()
    x=ElectricalSignal(np.zeros(g.N),g)
    v=ElectricalSignal(np.zeros(g.N),g,'V')
    g2=SimulationGrid(fs=512e9,N=g.N)
    other=ElectricalSignal(np.zeros(g2.N),g2)
    eye=EyeDiagram()
    with pytest.raises(TypeError): eye.measure(np.zeros(g.N),symbol_rate=32e9)
    with pytest.raises(TypeError): eye.measure_iq(x,np.zeros(g.N),symbol_rate=32e9)
    with pytest.raises(ValueError,match='unit'): eye.measure_iq(x,v,symbol_rate=32e9)
    with pytest.raises(ValueError,match='SimulationGrid'): eye.measure_iq(x,other,symbol_rate=32e9)


def test_plot_units_and_axes_no_data_mutation():
    g=grid()
    field=OpticalSignal(np.sqrt(1e-3)*np.ones(g.N),g)
    eye=EyeDiagram(max_traces=4).measure(field,symbol_rate=32e9)
    a=eye.traces.copy()
    ax=eye.plot(title='My optical eye')
    assert ax.get_ylabel()=='Optical power (mW)'
    assert ax.get_title()=='My optical eye'
    assert any(np.max(line.get_ydata())==pytest.approx(1) for line in ax.lines if len(line.get_ydata())>2)
    plt.close(ax.figure)
    ax=eye.plot(optical_unit='W')
    assert ax.get_ylabel()=='Optical power (W)'
    plt.close(ax.figure)
    np.testing.assert_array_equal(eye.traces,a)
    with pytest.raises(ValueError): eye.plot(optical_unit='dBm')
    with pytest.raises(ValueError): eye.plot(alpha=1.2)


def test_iq_plot_panels():
    g=grid()
    s=ElectricalSignal(np.sin(2*np.pi*4e9*g.t),g)
    pair=EyeDiagram(max_traces=5).measure_iq(s,s,symbol_rate=32e9)
    axes=pair.plot(title='Branch eyes')
    assert len(axes)==2
    assert axes[0].get_title()=='In-phase (I)'
    assert axes[1].get_title()=='Quadrature (Q)'
    plt.close(axes[0].figure)
    with pytest.raises(ValueError): pair.plot(axes=[axes[0]])
