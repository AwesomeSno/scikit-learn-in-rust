"""Strict downstream types for latent decompositions on Python 3.10 and later."""
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from typing_extensions import assert_type

from sklearn_rust import FactorAnalysis, FastICA


class Sources(FastICA):
    pass


class Factors(FactorAnalysis):
    pass


def contrast(x: NDArray[np.float64], *, alpha: float = 1.) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    values = np.tanh(alpha * x)
    return values, (alpha * (1. - values**2)).mean(axis=-1)


def check() -> None:
    rows = np.random.default_rng(166).normal(size=(64, 4))
    sparse = csr_matrix(rows[:3])
    names = ["a", "b", "c", "d"]
    ica = assert_type(
        Sources(2, fun=contrast, fun_args={"alpha": 1.2}, random_state=np.random.RandomState(4)).fit(rows),
        Sources,
    )
    assert_type(ica.components_, NDArray[np.float64])
    assert_type(ica.mixing_, NDArray[np.float64])
    assert_type(ica.n_iter_, int)
    assert_type(ica.converged_, bool)
    assert_type(ica.get_feature_names_out(names), NDArray[np.object_])
    values = assert_type(ica.transform(sparse), NDArray[np.float64])
    assert_type(ica.inverse_transform(values), NDArray[np.float64])
    assert_type(Sources(2, random_state=7).fit_transform(rows), NDArray[np.float64])

    model = assert_type(
        Factors(np.int64(2), svd_method="lapack", rotation="varimax",
                noise_variance_init=[1., 1., 1., 1.], random_state=7).fit(rows),
        Factors,
    )
    assert_type(model.components_, NDArray[np.float64])
    assert_type(model.mean_, NDArray[np.float64])
    assert_type(model.noise_variance_, NDArray[np.float64])
    assert_type(model.loglike_, list[float])
    assert isinstance(model.loglike_, list)
    assert_type(model.n_iter_, int)
    assert_type(model.get_covariance(), NDArray[np.float64])
    assert_type(model.get_precision(), NDArray[np.float64])
    assert_type(model.score_samples(rows), NDArray[np.float64])
    assert_type(model.score(rows), float)
    assert_type(model.transform(sparse), NDArray[np.float64])
    assert_type(model.fit_transform(rows), NDArray[np.float64])

    if TYPE_CHECKING:
        def wrong_contrast(x: NDArray[np.float64]) -> str:
            return "not a contrast pair"

        Sources(2, whiten="yes")  # type: ignore[arg-type]
        Sources(2, max_iter="ten")  # type: ignore[arg-type]
        Sources(2, fun=wrong_contrast)  # type: ignore[arg-type]
        Sources(2, fun_args="bad")  # type: ignore[arg-type]
        Sources(2, random_state=np.random.default_rng(1))  # type: ignore[arg-type]
        Factors(2, rotation="bad")  # type: ignore[arg-type]
        Factors(2, iterated_power=1.5)  # type: ignore[arg-type]
        model.get_covariance(1)  # type: ignore[call-arg]
        model.score_samples()  # type: ignore[call-arg]
        assert_type(model.set_params(n_components=1), Factors)
        assert_type(model.get_params(deep=False), dict[str, Any])


if __name__ == "__main__":
    check()
