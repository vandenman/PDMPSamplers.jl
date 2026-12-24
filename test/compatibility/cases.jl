const cases = [
    (:zigzag,:fixed), (:bps,:fixed), (:identity,:fixed),
    (:diagonal,:fixed), (:dense,:fixed), (:lowrank,:empirical),
    (:diagonal,:empirical), (:dense,:empirical),
    [(s,a) for s in (:diagonal,:dense,:sparse,:block)
           for a in (:laplace,:mean,:relative,:fitted_empirical)]...,
    (:dense,:curvature), (:block,:curvature)
]
