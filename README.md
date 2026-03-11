# `ircurves`

Algorithms for the construction of interest rate curves in Python 3.

## Table of Contents

- [Overview](#overview)
- [Project Status](#project-status)
- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [API Overview](#api-overview)
- [License](#license)
- [Contact](#contact)
- [References](#references)

## Overview

This package provides tools for building and working with interest rate curves using market-standard bootstrapping algorithms and conventions. It includes curve models based on common interpolation methods, specialized containers for market data, and various utilities for date arithmetic.

The package is designed for financial analysts and quantitative researchers who need to construct interest rate curves from market-quoted instruments such as deposits, forward rate agreements, futures, and swaps.

See the [Quick Start](#quick-start) section for a minimal working example, or the [demo](notebooks/demo.ipynb) for a realistic example application.

## Project Status

**Development Status**: Alpha (v0.1.0)

This package is currently in active development. The API is subject to change, and the package has not yet been published to PyPI.

## Features

**Curve construction made simple.**

Building an interest rate curve is usually a tedious process. This package enables users to obtain consistent curves from any set of quoted plain-vanilla instruments with minimal effort. Instrument specificities are automatically accounted for during the fitting process. Common bootstrapping quirks such as maturity gaps, stub rates, and serial FRAs are handled with little to no user intervention.

**Additional features:**

- **Market-standard bootstrapping** algorithms, including linear and cubic spline interpolation on zero-coupon rates and log discount factors.
- **Dual-curve framework support**, where a separate OIS curve is used for discounting.
- **Straightforward interpolation** of discount factors and zero-coupon rates off any fitted curve, with extrapolation support.
- **User-friendly data containers** for market-quoted instruments.
- **Datetime utilities** for business date arithmetic and year fraction calculations.
- **Built-in market conventions** for date rolling and day counting.

## Requirements

```
- Python >= 3.12
- numpy >= 2.4
- pandas >= 2.3
- scipy >= 1.16
```

## Installation

### Build from Source

Since the package is not yet published to PyPI, you can install it directly from the source code:

```bash
git clone https://github.com/antgustin/ircurves.git
cd ircurves
pip install -e .
```

## Quick Start

Here is a minimal example showcasing the package's functionalities.
```python
import numpy as np
from ircurves import InterestRateCurve, ZeroQuote, DayCountConvention
```

We need to start with a set of market quotes. Here we generate a few zero-coupon quotes; the package includes utilities to create this set from actual market data.
```python
quotes = []
for rate, date_mat in [(.01, "2026-03-25"), (.02, "2026-05-25"), (.03, "2026-08-25")]:
    quotes.append(
        ZeroQuote(
            rate=rate, 
            date_ref="2026-02-23", 
            date_spot="2026-02-25",
            date_fix="2026-02-25", 
            date_mat=date_mat, 
            day_count=DayCountConvention.ACT_360,
        )
    )
```

Now that the data is ready, we can create and fit the curve model.
```python
curve = InterestRateCurve(method="step_forward")  # Linear on log-discounts
curve.fit(quotes)
```

Finally, we can interpolate discount factors at any relevant date using the fitted curve. Values at maturity dates outside of the instrument set are automatically extrapolated.
```python
dates = ["2026-03-25", "2026-06-30", "2026-12-31"]
dfs = curve.predict_df(dates)

print(dfs.round(4))
```
```
[0.9992 0.9911 0.9714]
```

See the [demo](notebooks/demo.ipynb) for a more detailed example application.

## API Overview

### Main Components

**`InterestRateCurve`**  
Main class for fitting interest rate curves and subsequent interpolation. Supports various interpolation methods.

**`ZeroQuote`, `SwapQuote`**  
Specialized containers for market-quoted instruments, representing zero-coupon  instruments (e.g. deposits, FRAs) and plain-vanilla IRS.

**`offset_business_date`, `year_fraction`**  
Functions for business date arithmetic and year-fraction calculations.

**`DayCountConvention`, `RollConvention`**  
Enumerations for market conventions used in date arithmetic.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## Contact

**Author**: Antoine Gustin  
**Email**: antoine.gustin@gmail.com  
**Repository**: https://github.com/antgustin/ircurves  
**Issues**: https://github.com/antgustin/ircurves/issues

## References

The various bootstrapping algorithms included in this package are based on the following references:

- Ametrano, F., Bianchetti, M. (2013). *Everything you always wanted to know about multiple interest rate curve bootstrapping but were afraid to ask*. SSRN.
- Bloomberg (2016). *Building the Bloomberg Interest Rate Curve - Definitions and Methodology*.
- Hagan, P., West, G. (2005). *Methods for Constructing a Yield Curve*. WILMOTT magazine.
