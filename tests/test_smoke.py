from doebayesopt import ProtocolSpace, CostAwareDOptimalDesign


def test_first_design_smoke():
    space = ProtocolSpace(random_state=1)
    pool = space.sample(512, method="sobol")
    design = CostAwareDOptimalDesign(n_select=16, random_state=1).fit_select(pool)
    assert len(design) == 16
    assert (design["total_tube_volume_uL"] <= 1500).all()
