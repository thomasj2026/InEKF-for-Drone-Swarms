"""Tests for comms.py: topology, delay/jitter/drop model, and use with PyBullet data."""

import numpy as np
import pytest

import comms
import lie
import sensors
from comms import CYCLE_EDGES, Network
from conftest import NUM_DRONES

X0, P0 = np.eye(5), np.eye(9)


def const_estimate(j):
    return X0, P0


def run(net, t_end, dt, get_estimate=const_estimate):
    """Drive the network on a fixed tick grid; return all delivered messages."""
    out = []
    for k in range(int(round(t_end / dt)) + 1):
        t = k * dt
        net.broadcast_due(t, get_estimate)
        out += [(t, m) for m in net.deliver(t)]
    return out


# -- topology -----------------------------------------------------------------

def test_cycle_topology_matches_sensor_pairs():
    net = Network(4, CYCLE_EDGES)
    assert [net.neighbours(i) for i in range(4)] == [[1, 3], [0, 2], [1, 3], [0, 2]]
    directed = {(i, j) for i in range(4) for j in net.neighbours(i)}
    assert directed == set(sensors.CYCLE_PAIRS)


@pytest.mark.parametrize("kwargs", [dict(edges=[(0, 0)]), dict(edges=[(0, 4)]),
                                    dict(rate=0.0), dict(delay=-0.1),
                                    dict(jitter=-0.1), dict(p_drop=1.5)])
def test_invalid_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        Network(4, **kwargs)


def test_radius_edges_on_simulated_formation(flight):
    """Diamond side ~1.41 m, diagonal 2 m: a 1.6 m radius gives the cycle graph."""
    edges = comms.radius_edges(flight.states[0, :, 0:3], radius=1.6)
    assert {frozenset(e) for e in edges} == {frozenset(e) for e in CYCLE_EDGES}
    assert len(comms.radius_edges(flight.states[0, :, 0:3], radius=2.5)) == 6


# -- timing -------------------------------------------------------------------

def test_zero_delay_delivers_immediately_to_both_neighbours():
    net = Network(4, CYCLE_EDGES, rate=10.0)
    net.broadcast_due(0.0, const_estimate)
    msgs = net.deliver(0.0)
    assert sorted((m.sender, m.receiver) for m in msgs) == sorted(sensors.CYCLE_PAIRS)
    assert all(m.delay == 0.0 and m.seq == 0 for m in msgs)
    assert net.in_flight() == 0
    assert net.stats.sent == net.stats.delivered == 8


def test_fixed_delay_and_broadcast_grid():
    dt, rate, delay, t_end = 1 / 48, 10.0, 0.1, 2.0
    net = Network(4, CYCLE_EDGES, rate=rate, delay=delay)
    delivered = run(net, t_end, dt)
    for t_rx, m in delivered:
        assert m.delay == pytest.approx(delay)
        assert t_rx + 1e-9 >= m.t_arrival and t_rx - m.t_arrival < dt  # first tick after arrival
    # one broadcast per period per drone, on a drift-free grid
    sends = sorted({(m.sender, m.seq, m.t_send) for _, m in delivered})
    per_drone = [[t for s, _, t in sends if s == j] for j in range(4)]
    for ts in per_drone:
        # n-th send is the first tick at or after n * period (no accumulated drift)
        grid = np.arange(len(ts)) / rate
        assert np.all(np.asarray(ts) + 1e-9 >= grid) and np.all(np.asarray(ts) - grid < dt)
        assert len(ts) == pytest.approx((t_end - delay) * rate, abs=1)
    # seq numbers are consecutive per sender
    for j in range(4):
        seqs = [s for (snd, s, _) in sends if snd == j]
        assert seqs == list(range(len(seqs)))


def test_payload_is_copied_on_send():
    net = Network(2, [(0, 1)], delay=0.5)
    X, P = np.eye(5), np.eye(9)
    net.send(0, 0.0, X, P)
    X[:] = 7.0
    P[:] = 7.0
    (m,) = net.deliver(1.0)
    np.testing.assert_array_equal(m.X_hat, np.eye(5))
    np.testing.assert_array_equal(m.P, np.eye(9))


# -- drops and jitter ---------------------------------------------------------

def test_drop_all_and_drop_rate():
    net = Network(4, CYCLE_EDGES, p_drop=1.0, seed=0)
    assert run(net, 1.0, 0.02) == [] and net.stats.drop_rate == 1.0
    net = Network(4, CYCLE_EDGES, rate=50.0, p_drop=0.3, seed=0)
    run(net, 20.0, 0.02)
    assert net.stats.sent > 3000
    assert net.stats.drop_rate == pytest.approx(0.3, abs=0.03)
    assert net.stats.sent == net.stats.dropped + net.stats.delivered + net.in_flight()


def test_matched_realizations_across_delay_levels():
    """Same seed -> identical set of dropped messages whatever the delay/jitter."""
    def survivors(delay, jitter):
        net = Network(4, CYCLE_EDGES, rate=20.0, delay=delay, jitter=jitter,
                      p_drop=0.4, seed=123)
        return {(m.sender, m.receiver, m.seq) for _, m in run(net, 5.0, 0.01)
                if m.t_send <= 4.0}
    assert survivors(0.0, 0.0) == survivors(0.3, 0.0) == survivors(0.1, 0.2)


def test_jitter_bounds_and_fifo():
    kw = dict(num_drones=4, edges=CYCLE_EDGES, rate=50.0, delay=0.05, jitter=0.2, seed=1)
    net = Network(**kw)
    delivered = run(net, 5.0, 0.005)
    delays = np.array(net.stats.delays)
    assert delays.min() >= 0.05 - 1e-12 and delays.max() < 0.25
    assert net.stats.out_of_order > 0          # jitter > period -> reordering
    arrivals = [m.t_arrival for _, m in delivered]
    assert arrivals == sorted(arrivals)        # deliver() pops in arrival order

    net = Network(fifo=True, **kw)
    delivered = run(net, 5.0, 0.005)
    assert net.stats.out_of_order == 0
    for link in sensors.CYCLE_PAIRS:
        sends = [m.t_send for _, m in delivered if (m.sender, m.receiver) == link]
        assert sends == sorted(sends)


def test_set_edges_keeps_messages_in_flight():
    net = Network(4, CYCLE_EDGES, delay=1.0)
    net.send(0, 0.0, X0, P0)                   # to 1 and 3
    net.set_edges([(0, 2)])
    net.send(0, 0.1, X0, P0)                   # to 2 only
    msgs = net.deliver(2.0)
    assert sorted((m.receiver, m.seq) for m in msgs) == [(1, 0), (2, 1), (3, 0)]


def test_message_size():
    assert comms.message_bytes() == 256
    net = Network(2, [(0, 1)])
    net.send(0, 0.0, X0, P0)
    net.deliver(0.0)
    assert net.stats.bytes_delivered == 256


# -- end to end with PyBullet ground truth -------------------------------------

def test_delayed_estimates_from_simulated_flight(flight):
    """Broadcast each drone's true SE_2(3) state; receivers get the state at t_send."""
    delay = 0.1
    net = Network(NUM_DRONES, CYCLE_EDGES, rate=10.0, delay=delay, p_drop=0.2, seed=0)
    k_of = {}

    def truth(j, k):
        s = flight.states[k, j]
        return lie.make(sensors.quat_to_rot(s[3:7]), s[10:13], s[0:3])

    received = 0
    for k, t in enumerate(flight.t):
        k_of[round(t, 9)] = k
        net.broadcast_due(t, lambda j: (truth(j, k), np.eye(9) * 0.01 * (j + 1)))
        for m in net.deliver(t):
            assert m.receiver in net.neighbours(m.sender)
            np.testing.assert_array_equal(m.X_hat, truth(m.sender, k_of[round(m.t_send, 9)]))
            np.testing.assert_array_equal(m.P, np.eye(9) * 0.01 * (m.sender + 1))
            # the delivered estimate is stale: it differs from the sender's current truth
            if t - m.t_send > 0.05:
                assert np.linalg.norm(lie.right_error(m.X_hat, truth(m.sender, k))) > 0
            received += 1
    assert received > 0.6 * 8 * 10 * (flight.t[-1] - delay)
