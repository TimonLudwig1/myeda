import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as stats
import math
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _mark_test_values(test_type: str, observed: float, critical_value: float, p_value: float, fig, ax, x, y, dist_type: str):
    ax.axvline(observed, color="#c0392b", lw=2, label=f"observed = {observed:.3g}")
    if test_type == "right" or test_type == "left":
        ax.axvline(critical_value, color="blue", linestyle="--", label=f"critical value = {critical_value:.3g}")
        if dist_type == "pdf":
            ax.set_ylabel("density")
            if test_type == "left":
                ax.fill_between(x,y,where=(x <= observed),color="#c0392b",alpha=0.25,label=f"p-value = {p_value:.3g}")
            else:
                ax.fill_between(x,y,where=(x >= observed),color="#c0392b",alpha=0.25,label=f"p-value = {p_value:.3g}")
        else:
            ax.set_ylabel("probability")
            if test_type == "left":
                ax.axhline(p_value, color="green", lw=2, label=f"p-value = {p_value:.3g}")
            else:
                ax.axhline(1 - p_value, color="green", lw=2, label=f"1 - p-value = {1 - p_value:.3g}")
    elif test_type == "two":
        ax.axvline(critical_value, color="blue", linestyle="--", label=f"critical value = ±{critical_value:.3g}")
        ax.axvline(observed*(-1), color="#c0392b", lw=2)
        ax.axvline(critical_value*(-1), color="blue", linestyle="--")
        if dist_type == "pdf":
            ax.fill_between(x,y,where=(x >= abs(observed)),color="#c0392b",alpha=0.25, label=f"p-value = {p_value:.3g}")
            ax.fill_between(x,y,where=(x <= abs(observed)*(-1)),color="#c0392b",alpha=0.25)
            ax.set_ylabel("density")
        else:
            ax.set_ylabel("probability")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()

def _plot_normal(
        mu: float, 
        var: float, 
        test_type: str | None = None, 
        critical_value: float | None = None, 
        observed: float | None = None, 
        p_value: float | None = None, 
        dist_type: str | None = None,
        show: bool = False
):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sigma = math.sqrt(var)
    x = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)
    if dist_type == "pdf":
        y = stats.norm.pdf(x, mu, sigma)
    elif dist_type == "cdf":
        y = stats.norm.cdf(x, mu, sigma)
    else:
        raise ValueError(f"Invalid distribution type. Expected: cdf or pdf, got {dist_type}")
    ax.plot(x, y, color="#333333", lw=2)
    
    if test_type and critical_value and observed and p_value:
        _mark_test_values(test_type=test_type, observed=observed, critical_value=critical_value, p_value=p_value, fig=fig, ax=ax, x=x, y=y, dist_type=dist_type)
        ax.set_xlabel("z" if (mu, sigma) == (0, 1) else "x")
        ax.set_title(f"N({mu:g}, {sigma:g}²), {test_type} test")
    else:
        ax.set_title(f"N({mu:g}, {sigma:g}²)")
    if show:
        plt.tight_layout()
        plt.show()

    return fig, ax

def _plot_t(
        mu: float,
        var: float,
        dof: float,
        test_type: str | None = None,
        critical_value: float | None = None,
        observed: float | None = None,
        p_value: float | None = None,
        dist_type: str | None = None,
        show: bool = False,
) -> tuple:

    fig, ax = plt.subplots(figsize=(7, 3.6))
    sigma = math.sqrt(var)
    x = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)
    if dist_type == "pdf":
        y = stats.t.pdf(x, dof, mu, sigma)
    elif dist_type == "cdf":
        y = stats.t.cdf(x, dof, mu, sigma)
    else: 
        raise ValueError(f"Invalid distribution type. Expected: cdf or pdf, got {dist_type}")
    ax.plot(x, y, color="#333333", lw=2)

    if test_type and critical_value and observed and p_value:
        ax.set_title(f"t({mu}, {sigma}²), {test_type}")
        _mark_test_values(test_type=test_type, observed=observed, critical_value=critical_value, p_value=p_value, fig=fig, ax=ax, x=x, y=y, dist_type=dist_type)
        ax.set_xlabel("t")
    else:
        ax.set_title(f"t({mu:g}, {sigma:g}²)")
    if show:
        plt.tight_layout()
        plt.show()

    return fig, ax

def _plot_chi2(
        dof: int, 
        test_type: str | None = None, 
        critical_value: float | None = None,
        observed: float | None = None, 
        p_value: float | None = None, 
        dist_type: str | None = None,
        show: bool = False,
) -> tuple:

    fig, ax = plt.subplots(figsize=(7, 3.6))

    x = np.linspace(0, stats.chi2.ppf(0.99, dof), 500)
    if dist_type == "pdf":
        y = stats.chi2.pdf(x, dof)
    elif dist_type == "cdf":
        y = stats.chi2.cdf(x, dof)
    else: 
        raise ValueError(f"Invalid distribution type. Expected: cdf or pdf, got {dist_type}")

    ax.plot(x, y, color="#333333", lw=2)
    ax.set_xlabel("χ²")

    if test_type and critical_value and observed and p_value:
        ax.set_title(f"Chi-Square PDF (df: {dof}) {test_type}")
        _mark_test_values(
            test_type=test_type, 
            observed=observed, 
            critical_value=critical_value, 
            p_value=p_value, 
            fig=fig, 
            ax=ax, 
            x=x, 
            y=y,
            dist_type=dist_type
        )
    else:
        ax.set_title(f"Chi-Square PDF (df: {dof})")
    if show:
        plt.tight_layout()
        plt.show()

    return fig, ax

def plot_normal_pdf(
        mu: float, 
        var: float, 
        test_type: str | None = None, 
        critical_value: float | None = None, 
        observed: float | None = None, 
        p_value: float | None = None, 
        show: bool = False
) -> tuple:
    
    return _plot_normal(
        mu = mu,
        var = var,
        test_type=test_type,
        critical_value=critical_value,
        observed=observed,
        p_value=p_value,
        show=show,
        dist_type="pdf",
    )

def plot_normal_cdf(
        mu: float, 
        var: float, 
        test_type: str | None = None, 
        critical_value: float | None = None, 
        observed: float | None = None, 
        p_value: float | None = None, 
        show: bool = False
) -> tuple:

    return _plot_normal(
        mu = mu,
        var = var,
        test_type=test_type,
        critical_value=critical_value,
        observed=observed,
        p_value=p_value,
        show=show,
        dist_type="cdf",
    )

def plot_t_pdf(
        mu: float,
        var: float,
        dof: float,
        test_type: str | None = None,
        critical_value: float | None = None,
        observed: float | None = None,
        p_value: float | None = None,
        show: bool = False,
) -> tuple:

    return _plot_t(
        mu=mu, 
        var=var,
        dof=dof,
        test_type=test_type,
        critical_value=critical_value,
        observed=observed,
        p_value=p_value,
        show=show,
        dist_type="pdf"
    )

def plot_t_cdf(
        mu: float,
        var: float,
        dof: float,
        test_type: str | None = None,
        critical_value: float | None = None,
        observed: float | None = None,
        p_value: float | None = None,
        show: bool = False,
) -> tuple:

    return _plot_t(
        mu=mu, 
        var=var,
        dof=dof,
        test_type=test_type,
        critical_value=critical_value,
        observed=observed,
        p_value=p_value,
        show=show,
        dist_type="cdf"
    )

def plot_chi2_pdf(
        dof: int, 
        test_type: str | None = None, 
        critical_value: float | None = None,
        observed: float | None = None, 
        p_value: float | None = None, 
        show: bool = False,
) -> tuple:

    return _plot_chi2(
        dof=dof,
        test_type=test_type,
        critical_value=critical_value,
        observed=observed,
        p_value=p_value,
        show=show,
        dist_type="pdf"
    )

def plot_chi2_cdf(
        dof: int, 
        test_type: str | None = None, 
        critical_value: float | None = None,
        observed: float | None = None, 
        p_value: float | None = None, 
        show: bool = False,
) -> tuple:

    return _plot_chi2(
        dof=dof,
        test_type=test_type,
        critical_value=critical_value,
        observed=observed,
        p_value=p_value,
        show=show,
        dist_type="cdf"
    )