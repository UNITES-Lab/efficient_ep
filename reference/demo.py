"""A/B/C/D on independent synthetic calibration and test routes."""

import numpy as np
from .routing import profile, place_ep8, forward
from .archived_solver import units_from_graph


def main():
    gen = np.random.default_rng(14)

    # Synthetic correlated routing. Unlike the paper this example uses tiny linear experts.
    def routes(n):
        ids = np.arange(256)
        clusters = gen.integers(0, 32, size=n)
        logits = gen.standard_normal((n, 256)) + 2.0 * (ids // 8 == clusters[:, None])
        return np.argsort(-logits, axis=1)[:, :8]

    train, test = routes(2048), routes(256)
    _, graph = profile(train, 256)
    original = units_from_graph(graph, 32)
    hexa, status = place_ep8(train)
    x, weights = gen.normal(size=(256, 8)), gen.normal(size=(256, 8, 4))
    scores = gen.random(test.shape)
    scores /= scores.sum(1, keepdims=True)
    target = (np.einsum("ti,tkio->tko", x, weights[test]) * scores[..., None]).sum(1)
    src = np.arange(len(test)) % 8
    domains = np.arange(8) // 2
    print("Synthetic CPU check | CP-SAT", status)
    print("arm   compute CV   comm CV    rho   cross-domain dispatch rows    max error")
    for arm in "ABCD":
        layout = original if arm in "AB" else hexa
        y, plan = forward(x, test, scores, weights, layout, src, domains, arm in "BD")
        np.testing.assert_allclose(y, target, rtol=1e-11, atol=1e-11)
        print(
            f"{arm}       {plan.assignment_cv:6.3f}    {plan.communication_cv:6.3f}   {plan.rho:5.2f}   {plan.remote_rows:8d}                   {abs(y - target).max():.2e}"
        )


if __name__ == "__main__":
    main()
