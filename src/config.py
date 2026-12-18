"""All experiment parameters (module-level variables only)."""

# ---------------------------------------------------------------- common
SEED = 20240601  # base random seed for all synthetic generators; not specified in the paper
TOL_FEAS = 1e-7  # tolerance (price units) for LP feasibility / inequality checks; not specified in the paper
TOL_DUALITY = 1e-6  # absolute tolerance on |primal - dual| LP values; not specified in the paper
MIN_Q_POSITIVE = 1e-6  # smallest admissible min_k q_k for "strictly positive" Q (paper: Q({w})>0); not specified in the paper
MIXING_EPS = (1e-1, 1e-2, 1e-3, 1e-4)  # epsilon weights of the mixing argument (Thm 2.2 / 3.2 proofs); not specified in the paper
RESULTS_DIR = "results"  # output directory for summary tables and static figures

# ---------------------------------------------------------------- synthetic single-period markets (Sec. 2)
SP_K_RANGE = (2, 8)  # number of states K, inclusive range (experiment design, Sec. 2.1)
SP_M_RANGE = (1, 3)  # number of risky assets M, inclusive range (experiment design, Sec. 2.1)
SP_SPREAD_MAX = 0.3  # upper bound of the proportional half-spread lambda in [0,1] (Sec. 2.1 special case)
SP_PRICE_RANGE = (0.5, 1.5)  # range of the initial mid price; not specified in the paper
SP_TERMINAL_VOL_RANGE = (0.02, 0.5)  # range of the std of lognormal terminal mid-price log-returns; not specified in the paper
SP_DRIFT_RANGE = (-0.6, 0.6)  # range of mean log-drift of terminal mid prices; controls the share of arbitrage markets
SP_NOISE_SPREAD_PROB = 0.5  # probability that the terminal spread is state-dependent random (otherwise proportional)
SP_P_FAMILY_SIZE = (1, 4)  # number of physical measures in the family P, inclusive range; not specified in the paper
SP_CLAIM_SCALE = 1.0  # scale of random cash claims X; not specified in the paper

# ---------------------------------------------------------------- exp 1 (Thm 2.1, 2.2, Lemma 2.1)
EXP1_N_MARKETS = 1500  # number of random markets
EXP1_N_CLAIMS = 5  # random cash claims per arbitrage-free market
EXP1_N_LEMMA_TRIALS = 500  # random (P, X) pairs for Lemma 2.1

# ---------------------------------------------------------------- exp 2 (Thm 2.3, 2.4)
EXP2_N_MARKETS = 1500  # number of random markets
EXP2_N_CLAIMS = 5  # random cash claims per NA^+ market
EXP2_M_MAX = 2  # maximum number of risky assets (experiment design)

# ---------------------------------------------------------------- exp 3 (Def. 2.4, 2.5, Cor. 2.1, Thm 2.5, Example 2.1)
EXP3_N_MARKETS = 1500  # number of random (market, family Q) pairs
EXP3_Q_FAMILY_SIZE = (1, 4)  # number of measures in the random family Q, inclusive range; not specified in the paper
EXP3_N_OBSTRUCTION = 2000  # random (h, Q, S*) triples for the obstruction inequality
EX21_SPREAD = (0.45, 0.50)  # initial bid/ask of both assets, Example 2.1
EX21_TERMINAL = ((1.2, 0.1), (0.1, 1.2))  # terminal prices S_m(1; w1), S_m(1; w2) for m=1,2, Example 2.1
EX21_PORTFOLIO = (-1.0, 1.0, 1.0)  # (h_0, h_1, h_2), Example 2.1

# ---------------------------------------------------------------- multi-period trees (Sec. 3)
TREE_K_CHOICES = (2, 3)  # states per date (experiment design, Sec. 3.1)
TREE_T_CHOICES = (1, 2, 3)  # horizons (experiment design, Sec. 3.1)
TREE_M_CHOICES = (1, 2)  # risky assets (experiment design, Sec. 3.1)
TREE_MAX_NODES = 400  # cap on total number of tree nodes (keeps LPs small)
TREE_SPREAD_MAX = 0.25  # maximum proportional half-spread; not specified in the paper
TREE_STEP_VOL = 0.25  # std of the one-step log-return of mid prices; not specified in the paper
TREE_DRIFT_RANGE = (-0.1, 0.1)  # range of per-market mean log-drift; controls arbitrage share
TREE_ZERO_SPREAD_PROB = 0.2  # probability an asset has zero spread at a node (no efficient friction)

# ---------------------------------------------------------------- exp 4 (Thm 3.1, Lemma 3.1, Remark 3.2, (3.14)-(3.17))
EXP4_N_MARKETS = 400  # number of random trees
EXP4_N_STRATEGIES = 20  # random self-financing strategies per CPS for the supermartingale check
EXP4_N_MEMBERSHIP_POINTS = 25  # random points per node for K~* membership (recursion vs LP)

# ---------------------------------------------------------------- exp 5 (Thm 3.2, Appendix A.1)
EXP5_N_MARKETS = 400  # number of random arbitrage-free trees
EXP5_N_CLAIMS = 3  # random cash claims per tree
EXP5_CLAIM_SCALE = 5.0  # scale of the payoff range of random claims ("wide payoff ranges")
TMIN_FRACTION = 1e-3  # lower bound on every terminal weight z_0(T,b) as a fraction of the largest attainable smallest weight t*, for the full-support supremum check; not specified in the paper

# ---------------------------------------------------------------- exp 6 (Thm 3.3, 3.4, Lemma 3.2, Appendix A.2)
EXP6_N_MARKETS = 400  # number of random constrained trees
EXP6_N_CLAIMS = 3  # random cash claims per NA^+ tree
EXP6_T_CHOICES = (2, 3)  # horizons (T=2 exercises intermediate spread bounds)

# ---------------------------------------------------------------- exp 7 (Thm 3.5, Example 3.1, (3.29)-(3.33))
EXP7_N_FAMILIES = 400  # random rectangular families on random trees
EXP7_KERNEL_WIDTH_RANGE = (0.0, 0.5)  # width of the admissible probability interval at each node; not specified in the paper
EXP7_MAX_VERTEX_COMBOS = 4096  # cap on product-of-vertex enumeration used for independent checks
EX31_TRANSITION_BOUNDS = (0.1, 0.9)  # bounds on Q(X_{t+1}=1|A_a), Example 3.1
EX31_SPREAD = (0.45, 0.50)  # bid/ask at dates 0,1, Example 3.1
EX31_TERMINAL = ((0.1, 1.2), (1.2, 0.1))  # terminal prices S_1(2), S_2(2) at X_2=0,1, Example 3.1
EX31_PORTFOLIO = (-1.0, 1.0, 1.0)  # (h_0(0), h_1(0), h_2(0)), Example 3.1
