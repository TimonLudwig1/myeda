# My EDA

![Status](https://img.shields.io/badge/status-active_development-yellow)

**Status:** Early WIP — currently working on implementing core standalone functions.

This repository contains some ideas I had for creating a little EDA / Statistics library, with a few helpful functions for making the EDA of new datasets easier and faster (originally, this repository was only created because I didn't like matplotlib and wanted to make fast, reusable plotting functions).

This is a hands-on learning project for coding and statistics, so the code is written by me without AI generation (outside of occasional sanity checks or getting unstuck).

Everything is still pretty much its first version, so the code isn't pretty yet and some edge cases might break existing features. At this stage, my main focus is building the core features first and refactoring later.

## What's Implemented

* **Autoplotting:** Automatically choosing a fitting plot based on the data types of passed columns
* **Distribution Plots:** Plot distribution CDFs and PDFs (currently Normal, $t$, and $\chi^2$)
* **Mean Testing:** $t$-tests (one-sample, Welch's, Student's, paired) and ANOVA
* **Proportion Testing:** $z$-tests (one- and two-sample), $\chi^2$ test of homogeneity, plus a function for automatically choosing the right test
* **Relationship Testing:** Pearson and Spearman correlation, $\chi^2$ test of independence, plus a function that chooses the right test based on a heuristic

## Planned Features

* **EDAHelper Class:** A class you can pass DataFrames into to call the standalone functions alongside extra tools for handling your data
  * Acts as a small workspace for your datasets, not just a collection of statistical and plotting functions
  * Multi-DataFrame management
  * Resetting/undoing operations made on the DataFrames
* **Distribution Methods:** Inspect and analyze the distribution of given values
* **Missing Value Handling:** Overviews, plots, and options to handle missing values
* **Outlier Handling:** Methods to identify take a closer look at and handle outliers
* **Dataset Overview:** A single method that gives a full-on overview of everything you need to get a first idea of what you're dealing with
* **Regressions:** Run SLR, MLR, GLR models alongside useful helpers for diagnostics and evaluation (for example multicollinearity checks, summary output tables, multiple model comparisons).
* **Exclusion Logging:** log observations that were dropped by filtering.
* **PIT**: probability integral transform and analysis of goodness of fit.
* **Sample Size Simulation:**
  * **Bootstrapping:** Resamples your existing observations with replacement
  * **Parametric simulation:** Fits a distribution and generates observations from it
  * **Monte Carlo simulation:** Repeatedly simulates samples and computes statistics
  * **Power analysis:** Estimates how sample size affects the probability of detecting an effect
* **Refactoring:** Cleaning up v1 prototypes into modular, documented functions
