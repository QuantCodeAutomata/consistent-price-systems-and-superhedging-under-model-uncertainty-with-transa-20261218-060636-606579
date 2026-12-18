"""Unit tests of the multi-period modules (Thms 3.1-3.5, Lemma 3.1, Example 3.1)."""
import numpy as np

from data.generate_synthetic import (example31_market, random_rectangular_family, random_tree_claim, random_tree_market)
from src import config
from src import tree_robust as tr
from src.tree import initial_nodes, terminal_nodes, subtree
from src.tree_cps import cps_from_dual, cps_violations, modified_slices, dual_membership_lp
from src.tree_lp import (find_tree_arbitrage, strictly_positive_dual, superhedge_dual, superhedge_primal)


def test_theorem_31_and_cps_construction(rng):
    n_na = n_arb = 0
    for _ in range(40):
        mkt = random_tree_market(rng)
        for a in initial_nodes(mkt.K):
            arb = find_tree_arbitrage(mkt, a)
            t_star, z = strictly_positive_dual(mkt, a)
            assert (arb is None) == (t_star > config.MIN_Q_POSITIVE)
            if arb is None:
                n_na += 1
                v = cps_violations(mkt, a, cps_from_dual(mkt, a, z))
                assert v["min_terminal_mass"] > 0
                assert max(v["spread"], v["martingale"], v["kernel_rows"], v["total_mass_error"]) < 1e-7
            else:
                n_arb += 1
                assert arb["C0"] <= 1e-7 and min(arb["V"].values()) >= -1e-7 and max(arb["V"].values()) > 0
    assert n_na > 5 and n_arb > 5


def test_theorem_32_strong_duality_and_ordering(rng):
    n = 0
    for _ in range(40):
        mkt = random_tree_market(rng)
        for a in initial_nodes(mkt.K):
            if find_tree_arbitrage(mkt, a) is not None:
                continue
            X = random_tree_claim(rng, mkt)
            pr, (du, _) = superhedge_primal(mkt, a, X), superhedge_dual(mkt, a, X)
            assert abs(pr.value - du.value) < config.TOL_DUALITY
            if find_tree_arbitrage(mkt, a, True) is None:
                prc, (duc, _) = superhedge_primal(mkt, a, X, True), superhedge_dual(mkt, a, X, True)
                assert abs(prc.value - duc.value) < config.TOL_DUALITY
                assert prc.value >= pr.value - 1e-7
            n += 1
    assert n > 10


def test_modified_cones_contain_martingale_shadow_prices(rng):
    checked = 0
    for _ in range(15):
        mkt = random_tree_market(rng, T=2, K=2)
        a = initial_nodes(2)[0]
        if find_tree_arbitrage(mkt, a) is not None:
            continue
        _, z = strictly_positive_dual(mkt, a)
        cps = cps_from_dual(mkt, a, z)
        for lev in subtree(a, mkt.K, mkt.T):
            for b in lev:
                assert dual_membership_lp(mkt, a, b, cps["S"][b])
        assert set(modified_slices(mkt, a)) >= {a}
        checked += 1
    assert checked > 3


def test_example_31_numbers():
    mkt, kernels = example31_market(), tr.example31_kernels()
    L, U = tr.minimal_processes(mkt, kernels)
    for b in L:
        if len(b) == 2:
            assert np.allclose(L[b], 0.45) and np.allclose(U[b], 1.09)
    ft = tr.feasibility_tests(mkt, L, U)
    assert ft["lower_feasible"] and not ft["upper_feasible"] and ft["ordering"]
    assert tr.system_exists_lp(mkt, kernels, "lower") and not tr.system_exists_lp(mkt, kernels, "upper")
    for a in initial_nodes(2):
        assert find_tree_arbitrage(mkt, a, constrained=True) is not None


def test_theorem_35_recursions_match_lp_and_ordering(rng):
    for i in range(60):
        mkt = random_tree_market(rng)
        kern = random_rectangular_family(rng, mkt.K, mkt.T, identical=(i % 3 == 0))
        L, U = tr.minimal_processes(mkt, kern)
        ft = tr.feasibility_tests(mkt, L, U)
        assert ft["ordering"] and (not ft["upper_feasible"] or ft["lower_feasible"])
        for kind, S, ok in (("lower", L, ft["lower_feasible"]), ("upper", U, ft["upper_feasible"])):
            lp = tr.system_exists_lp(mkt, kern, kind)
            assert lp is None or lp == ok
            assert not ok or tr.system_is_valid(mkt, kern, S, kind)
        agree = tr.agreement_condition(mkt, kern, L)
        assert agree == (tr.max_gap(L, U) <= config.TOL_FEAS)
        if i % 3 == 0:
            assert agree


def test_tower_identity_under_rectangularity(rng):
    for _ in range(20):
        mkt = random_tree_market(rng, K=2, T=2)
        kern = random_rectangular_family(rng, 2, 2)
        a = initial_nodes(2)[0]
        X = random_tree_claim(rng, mkt, scale=1.0)
        for upper in (True, False):
            direct = tr.direct_expectation(kern, 2, 2, a, X, upper)
            assert direct is not None
            assert abs(tr.nested_expectation(kern, 2, 2, a, X, upper) - direct) < 1e-9
