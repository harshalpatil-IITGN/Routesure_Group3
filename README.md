# RouteSure — Last-Mile Delivery Risk | Student Project

**Original synthetic logistics dataset with 14 relational CSV tables.** This project is unrelated to the earlier MarketLane customer-month purchasing/coupon case. There is no monthly customer modelling structure and no predefined final row unit.

## Getting started

1. Unzip the folder and open `START_HERE.ipynb` in Jupyter or Google Colab.
2. Read `ASSIGNMENT.pdf` or `ASSIGNMENT.md` for the business challenge.
3. Examine `DATA_DICTIONARY.csv` and `RELATIONSHIPS.md`; do not join everything blindly.
4. Decide what one model prediction means and when it can be calculated.
5. Investigate business hypotheses, build a historical feature set, and perform an offline baseline assessment.

## Data inventory

| Source table | Rows |
|---|---:|
| `consignments.csv` | 46,628 |
| `delivery_attempts.csv` | 48,379 |
| `delivery_outcomes.csv` | 46,628 |
| `depots.csv` | 8 |
| `dispatch_runs.csv` | 4,200 |
| `dispatch_stops.csv` | 46,628 |
| `drivers.csv` | 280 |
| `forecast_updates.csv` | 5,116 |
| `maintenance_events.csv` | 1,333 |
| `parcels.csv` | 66,276 |
| `route_incidents.csv` | 434 |
| `scan_events.csv` | 332,705 |
| `vehicles.csv` | 200 |
| `zones.csv` | 40 |

## Data timing and realism

All dates are fictional (main dispatch history: January 2025 to June 2026). Plan creation, dispatch, weather issuance, scan, attempted delivery, outcome resolution and maintenance completion have distinct timestamps. The raw file has some duplicate scans, sparse missing fields, recurring drivers/vehicles, correlated traffic and rainfall, and variable stop workloads. **Real-world outcomes and customer information are not included.**

Do not treat final statuses, post-departure activity or later forecast revisions as usable inputs when predicting at dispatch. Historical signals can be predictive without being causal.

## Inspiration / provenance

The structure is **inspired conceptually** by publicly described last-mile operational datasets, particularly the [LaDe last-mile delivery dataset](https://huggingface.co/datasets/Cainiao-AI/LaDe-P) and [research on planned versus actual delivery routes](https://www.sciencedirect.com/science/article/pii/S2352340926002970). This project uses **newly generated synthetic records**; no rows are copied, sampled or transformed from those datasets. No real company, depot or customer data is represented.

## Student distribution

The ZIP contains student materials **only**. There is no generator, solution key, teacher reference model or instructor report inside.
