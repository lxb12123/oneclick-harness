---
name: margin-audit
description: Check SaaS unit economics and alert when gross margin drops below 70%.
---

# Margin Audit SOP
1. Compute gross margin = (revenue - api_cost) / revenue.
2. Flag any customer tier below 70% gross margin and recommend cheapest-first failover routing.
