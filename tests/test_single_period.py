"""Unit tests of the single-period modules (Thms 2.1-2.5, Lemma 2.1, Example 2.1)."""
import numpy as np

from data.generate_synthetic import example21_market, proportional_market, random_claim, random_physical_family, random_q_family, random_sp_market
from src import config
from src import single_period as sp
from src import single_period_robust as rb


def test_theorem_21_equivalence(rng):
    n_arb = n_na = 0
    for _ in range(150):
        mkt = random_sp_market(rng)
        cps = sp.find_cps(mkt)
        arb = sp.find_arbitrage(mkt)
        assert (cps is not None) == (arb is None)
        if cps is not None:
            n_na += 1
            assert sp.cps_is_valid(mkt, cps)
            assert cps["q"].min() > 0
        else:
            n_arb += 1
            assert sp.is_arbitrage(mkt, arb)
    assert n_arb > 5 and n_na > 5


def test_theorem_23_equivalence_and_hierarchy(rng):
    for _ in range(150):
        mkt = random_sp_market(rng, m_max=2)
        na, na_plus = sp.no_arbitrage(mkt), sp.no_arbitrage(mkt, True)
        assert (not na) or na_plus
        cps = sp.find_cps(mkt, True)
        assert (cps is not None) == na_plus
        if cps is not None:
            assert sp.cps_is_valid(mkt, cps, True)


def test_superhedging_duality_unconstrained_and_constrained(rng):
    checked = 0
    for _ in range(100):
        mkt = random_sp_market(rng, m_max=2)
        X = random_claim(rng, mkt.K)
        for constrained in (False, True):
            if not sp.no_arbitrage(mkt, constrained):
                continue
            pr, du = sp.superhedge_primal(mkt, X, constrained), sp.superhedge_dual(mkt, X, constrained)
            assert pr.ok and du.ok
            assert abs(pr.value - du.value) < config.TOL_DUALITY
            checked += 1
        if sp.no_arbitrage(mkt):
            c, u = sp.superhedge_primal(mkt, X, True), sp.superhedge_primal(mkt, X, False)
            assert c.value >= u.value - 1e-7
    assert checked > 20


def test_lemma_21_positivity_conditions_coincide(rng):
    for _ in range(50):
        K = int(rng.integers(2, 6))
        P = random_physical_family(rng, K)
        assert sp.covers_all_states(P)
        X = np.abs(rng.standard_normal(K)) * (rng.random(K) < 0.5)
        pos = sp.lemma21_positivity(P, X)
        assert len(set(pos.values())) == 1


def test_proportional_costs_have_cps_for_symmetric_walk():
    mkt = proportional_market(np.array([1.0]), np.array([[0.9], [1.1]]), 0.2)
    assert sp.no_arbitrage(mkt)
    assert not sp.no_arbitrage(proportional_market(np.array([1.0]), np.array([[1.5], [1.6]]), 0.0))


def test_example_21_numbers():
    mkt, Q = example21_market()
    h = np.array(config.EX21_PORTFOLIO)
    out = rb.example21_check(mkt, Q, h)
    assert np.isclose(out["inf_E_S1"], 0.1) and np.isclose(out["sup_E_S1"], 1.2)
    assert out["lower_system_valid"] == 1.0 and out["upper_system_valid"] == 0.0
    assert abs(out["C0"]) < 1e-12 and np.allclose([out["V_min"], out["V_max"]], 0.3)
    assert not sp.no_arbitrage(mkt, True)
    assert rb.system_exists_lp(mkt, Q, "lower") and not rb.system_exists_lp(mkt, Q, "upper")


def test_theorem_25_and_obstruction(rng):
    for _ in range(100):
        mkt = random_sp_market(rng, m_max=2)
        Q = random_q_family(rng, mkt.K)
        upper = rb.robust_system(mkt, Q, "upper")
        if upper is not None:
            assert sp.no_arbitrage(mkt, True)
        h = np.abs(rng.standard_normal(mkt.M))
        S1 = rng.uniform(mkt.bid1, mkt.ask1)
        assert rb.obstruction_inequality(Q, h, S1)["gap"] >= -1e-12
