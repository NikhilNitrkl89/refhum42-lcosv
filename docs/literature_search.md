# Literature search log

The paper's related-work section (Section II) combined targeted reading with documented keyword searches of the Crossref index, so that recent work (2023-2026) was not missed.

- **Index:** Crossref REST API (`https://api.crossref.org/works`)
- **Date run:** 3 December 2026
- **Filters:** `from-pub-date:2023-01-01`, `type:journal-article`; results ranked by Crossref relevance (`query.bibliographic`)
- **Screening:** titles and venues of the top 25 results per query were screened for fleet-level maintenance, spares, or service-cost economics of robots or comparable multi-component assets. Abstracts of candidates were then read.

| # | Query | Total matches | Screened |
|---|---|---|---|
| 1 | `humanoid robot maintenance cost` | 162,654 | 25 |
| 2 | `humanoid robot total cost of ownership economic` | 519,683 | 25 |
| 3 | `humanoid robot deployment warehouse logistics` | 95,432 | 25 |
| 4 | `robot fleet maintenance spare parts optimization` | 354,392 | 25 |
| 5 | `robots as a service business model economics` | 1,257,306 | 25 |
| 6 | `industrial robot reliability preventive maintenance cost` | 393,118 | 25 |

Crossref's total counts are large because ranking is by relevance over all matching words; relevance falls off quickly after the first page.

## Included from this search

| Reference | Why it is cited |
|---|---|
| C. Ling, L. Yang, J. Lei, S. J. Bae, "Reliability-based preventive maintenance for a humanoid robot system under dependent competing failure processes," *IEEE Trans. Reliab.*, vol. 75, pp. 2037-2051, 2026, doi:10.1109/TR.2026.3696061 | Closest prior work: PM optimization for a single humanoid robot system (degradation plus shocks). Positions RefHum-42 as the fleet-level, discounted-cost complement. |
| Y. Zhou, Z. Li, K. Guo, L. Gu, H. Wei, "Integrated maintenance and spare parts inventory optimization with transshipments for multi-fleet systems," *Reliab. Eng. Syst. Saf.*, vol. 265, art. 111529, 2026, doi:10.1016/j.ress.2025.111529 | Recent joint maintenance-spares optimization for multi-fleet systems. |
| Y. Wang, W. Gao, X. Li, Y. Liu, "Joint optimization of performance-based contracting, condition-based maintenance and spare parts inventory for degrading production systems," *Reliab. Eng. Syst. Saf.*, vol. 243, art. 109845, 2024, doi:10.1016/j.ress.2023.109845 | Performance-based (service) contracts that set CBM and spares together, relevant to robot-as-a-service pricing. |

Each was cited only for what its abstract states (abstracts read via Semantic Scholar and IDEAS/RePEc on 3 Dec 2026).
