<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/banner-dark.jpg">
  <img src="figures/banner-light.jpg" alt="Flood forecasting for the Bengawan Solo. Personal project, 2026.">
</picture>

The Bengawan Solo is the longest river in Java. After heavy rain around Surakarta and Madiun, the flood wave needs days to reach Bojonegoro. This project builds a simple flood alert for Bojonegoro from open data and evaluates its reliability.

## Results

Within the river model, floods at Bojonegoro can be forecast three days ahead. A linear regression on five upstream reaches detects 32 of 37 events, with 6 false alarms. Its Nash-Sutcliffe efficiency (1 is a perfect forecast) is 0.95 at that lead time, against 0.71 for persistence, the assumption that today's discharge simply continues.

The main weakness is the river model itself. It reproduces three of six floods described in news reports. It misses the largest one, which began on 26 December 2007 and reached 165 villages, because the simulated discharge is normal on those days. An operational alert would need river gauges and local rainfall measurements.

## Study area

![Map of the Bengawan Solo basin with its rivers, six places and their lead time](figures/map.png)

*The black outline is the basin, about 14,700 km² in the GEOGLOWS river network, and thicker lines are larger rivers. The lead time is the delay at which changes in discharge at a place correlate best with those at Bojonegoro.*

## Example: the flood of January 2026

![Flow at three places and forecasts for Bojonegoro in January 2026](figures/flood_january_2026.png)

*The three-day forecast is close to the simulated peak but rises one day late.*

## Forecast skill

![Forecast quality and number of floods found for one to four days ahead](figures/forecast_quality.png)

*The regression is fitted to 1940 to 1999 and tested on 2000 to 2026.*

## Comparison with machine learning

![Skill and number of floods found by four forecast methods, one to seven days ahead](figures/model_comparison.png)

*All methods learn from 1940 to 1999 and are tested on 2000 to 2026. One day ahead, persistence finds every flood, but one day late.*

I also trained small neural networks and gradient boosted trees on the same reaches, with the flow of the last six days. Up to three days ahead they do not improve on the linear regression. Water that is already in the river moves downstream in a nearly linear way, which a linear regression describes well. At five and seven days the networks have a higher Nash-Sutcliffe efficiency (0.80 against 0.77 at five days), yet they find fewer floods (11 against 16 of 37), because they underestimate high flows. The alert therefore uses the linear regression. None of the methods knows the rainfall after the forecast is issued, which probably limits their skill at longer lead times.

## Comparison with reported floods

| Reported flood in Bojonegoro | Highest flow in the model | Alert in the model |
|---|---|---|
| 26 December 2007 to 7 January 2008, [165 villages](https://www.detik.com/jatim/berita/d-6571967/ngerinya-banjir-bengawan-solo-di-bojonegoro-pada-2007-2008) | 1,100 m³/s | none |
| Early February 2009, [116 villages](https://jatim.antaranews.com/berita/80197/warga-hilir-bengawan-solo-harmonis-dengan-banjir) | 3,330 m³/s | danger |
| About 20 February 2009, [100 villages](https://un-spider.org/node/1485) | 1,440 m³/s | none |
| 26 November to 1 December 2016, [570 houses](https://www.suarasurabaya.net/kelanakota/2016/570-Rumah-Warga-di-Bojonegoro-Terendam-Banjir-Luapan-Bengawan-Solo/) | 2,050 m³/s | watch |
| 23 February 2018, [red alert](https://bojonegorokab.go.id/berita/2995/banjir-bojonegoro-turun-siaga-ii) | 2,060 m³/s | watch |
| 22 January 2025, [six villages](https://lenteratoday.com/sebanyak-enam-desa-di-bojonegoro-terendam-banjir-bengawan-solo-status-siaga-merah/) | 1,010 m³/s | none |

![Highest flow of every rain year since 1941](figures/yearly_peaks.png)

*A hydrological year runs here from September to August. The three alert levels are the discharges with return periods of 2, 5 and 10 years.*

## Method

1. Read the daily discharge at seven places from GEOGLOWS, a global river model driven by the ERA5 reanalysis.
2. Take the annual maximum of each hydrological year and fit a Gumbel distribution. This gives the watch, warning and danger levels.
3. Fit a linear regression for the discharge at Bojonegoro some days ahead, using the last three days at Bojonegoro and at five upstream reaches.
4. Test it on later years. Days above the watch level that are less than ten days apart count as one event.
5. Compare the model with floods from news reports, with a tolerance of two days.

## Use for another river

```python
from rivers import flood

peaks = flood.yearly_peaks(flow)              # flow: daily values with dates
flood.return_level(peaks, 25)                 # flow that is passed once in 25 years
flood.alert(flow, peaks)                      # 0 normal, 1 watch, 2 warning, 3 danger
flood.forecast(flows, "bojonegoro", 3, "1999-12-31")
```

## How to run

```bash
pip install -r requirements.txt
python scripts/run_analysis.py      # writes results/ and figures/
python scripts/compare_models.py    # linear regression against machine learning, about half a minute
pytest
```

The flow data are included. `python scripts/download_flow.py` gets them again.

## Limitations

- All discharges are simulated. The forecast is tested against the same model that it is fitted to, so its skill would be lower with real gauges.
- The forecast does not use observed or predicted rainfall.
- The model probably does not represent the operation of the Wonogiri dam or of the flood channel to the sea.
- The six reported floods come from a quick search and are not a complete list.
- The river overflows at a certain water level, which need not match a discharge with a round return period. The three alert levels are not the official ones.
- This is not a warning service. For real warnings, follow BBWS Bengawan Solo and BPBD.

## Data

- [GEOGLOWS v2](https://registry.opendata.aws/geoglows-v2/), daily discharge from 1940 to 1 December 2026, river lines and catchments. `scripts/download_basin.py` prepares the lines and the basin outline.
- Coastlines: Natural Earth. Relief: [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/), downloaded with `scripts/download_elevation.py`.

## Author

Shulhan Al Khalidy. The code is released under the [MIT Licence](LICENSE).
