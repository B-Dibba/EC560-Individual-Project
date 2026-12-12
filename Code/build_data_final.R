
# build_data_final.R
# EC560 Final Project — Add within-market IVs + export for pyBLP
# Builds on checkpoint 2 (blp_airline_data.csv already exists)

library(tidyverse)

setwd("C:/Users/dibba/OneDrive/Desktop/University of Oregon/2nd Year/Theory of IO/EC560-Individual-Project")

proc_path <- "data/processed/"

# ── 1. Load checkpoint-2 processed data ──────────────────────────────────────
blp <- read_csv(paste0(proc_path, "blp_airline_data.csv"), show_col_types = FALSE)
cat("Loaded:", nrow(blp), "rows,", n_distinct(blp$market_id), "markets\n")

# ── 2. Apply flexible outside share (from build_data_2) ───────────────────────
blp <- blp %>%
  mutate(
    mkt_multiplier    = case_when(
      distance < 500  ~ 5L,
      distance < 1500 ~ 3L,
      TRUE            ~ 2L
    ),
    market_size_flex   = total_pax_actual * mkt_multiplier,
    share_flex         = actual_pax / market_size_flex,
    outside_share_flex = 1 - total_pax_actual / market_size_flex,
    y_logit_flex       = log(share_flex) - log(outside_share_flex)
  )

# ── 3. Existing IVs (already in the data) ────────────────────────────────────
# iv_blp_rival_logdist  — BLP rival log-distance (market-level, absorbed by mkt FE)
# iv_hausman            — Hausman cost shift (within-market: varies by carrier)
# iv_sw_rival           — Southwest presence dummy (market-level, absorbed by mkt FE)

# ── 4. NEW: Within-Market Instruments ────────────────────────────────────────
# Professor comment: "See if you can generate more within-market IVs for price."
# Need IVs that vary ACROSS CARRIERS within the SAME route
# After market FE, only within-market variation survives

cat("Building new within-market instruments...\n")

blp <- blp %>%
  group_by(market_id) %>%
  mutate(
    n_total_in_mkt  = n(),
    n_rivals        = n_total_in_mkt - 1,
    # ── IV-A: Rival average frac_nonstop (Gandhi & Houde 2020, style)
    # For carrier j: average nonstop fraction of competing carriers
    # Varies within market because each carrier's rivals differ in connectivity
    total_frac_ns       = sum(frac_nonstop),
    iv_rival_avg_ns     = (total_frac_ns - frac_nonstop) / pmax(n_rivals, 1),
    
    # ── IV-B: Differentiation IV (Gandhi & Houde 2020)
    # Measures how far carrier j's nonstop fraction deviates from rivals' average
    # d_j = n_rivals × |frac_nonstop_j - rival_avg_j|
    # More differentiated carriers face less elastic demand → higher prices
    # Exogeneity: nonstop fraction determined by aircraft/hub network, not ξ_jt
    iv_diff_ns          = n_rivals * abs(frac_nonstop - iv_rival_avg_ns),
    
    # ── IV-C: Hausman squared (nonlinear transformation for extra moment)
    # Adds a nonlinear dimension to Hausman cost variation
    iv_hausman_sq       = iv_hausman^2
  ) %>%
  ungroup()

cat("IV-A (rival avg nonstop): mean =", round(mean(blp$iv_rival_avg_ns, na.rm=T), 4),
    "std =", round(sd(blp$iv_rival_avg_ns, na.rm=T), 4), "\n")
cat("IV-B (differentiation):  mean =", round(mean(blp$iv_diff_ns, na.rm=T), 4),
    "std =", round(sd(blp$iv_diff_ns, na.rm=T), 4), "\n")
cat("IV-C (Hausman sq):       mean =", round(mean(blp$iv_hausman_sq, na.rm=T), 4),
    "std =", round(sd(blp$iv_hausman_sq, na.rm=T), 4), "\n")

# ── 5. Export for pyBLP ───────────────────────────────────────────────────────
# pyBLP requires: market_ids, shares, prices, firm_ids
# Instruments must be named demand_instruments0, demand_instruments1, ...
# Columns with market FE spec instruments (only within-market ones survive):
#   demand_instruments0 = iv_hausman        (best within-market IV)
#   demand_instruments1 = iv_diff_ns        (new differentiation IV)
#   demand_instruments2 = iv_rival_avg_ns   (rival service quality)
#   demand_instruments3 = iv_hausman_sq     (nonlinear Hausman)
# Keep BLP rival distance and SW dummy for the carrier-FE spec:
#   demand_instruments4 = iv_blp_rival_logdist
#   demand_instruments5 = iv_sw_rival

blp_pyblp <- blp %>%
  transmute(
    # pyBLP required identifiers
    market_ids          = market_id,
    firm_ids            = carrier,
    # Shares (must be > 0 and sum < 1 within market)
    shares              = share_flex,
    # Endogenous price
    prices              = price,
    # Exogenous characteristics (for X1 formulation)
    log_dist            = log(distance + 1),
    frac_nonstop        = frac_nonstop,
    distance            = distance,
    # Instruments
    demand_instruments0 = iv_hausman,
    demand_instruments1 = iv_diff_ns,
    demand_instruments2 = iv_rival_avg_ns,
    demand_instruments3 = iv_hausman_sq,
    demand_instruments4 = iv_blp_rival_logdist,
    demand_instruments5 = iv_sw_rival,
    # Keep for diagnostics and report
    actual_pax,
    total_pax_actual,
    market_size_flex,
    outside_share_flex,
    mkt_multiplier,
    n_rivals,
    y_logit_flex,
    product_ids         = paste0(market_id, "_", carrier)
  )

# Sanity checks
cat("\n=== Sanity Checks for pyBLP ===\n")
cat("All shares > 0:", all(blp_pyblp$shares > 0, na.rm = TRUE), "\n")
cat("All prices > 0:", all(blp_pyblp$prices > 0, na.rm = TRUE), "\n")
mkt_sums <- blp_pyblp %>% group_by(market_ids) %>% summarise(tot = sum(shares))
cat("All market share sums < 1:", all(mkt_sums$tot < 1), "\n")
cat("Max market share sum:", round(max(mkt_sums$tot), 4), "\n")
cat("Rows:", nrow(blp_pyblp), "\n")
cat("Markets:", n_distinct(blp_pyblp$market_ids), "\n")
cat("Carriers:", n_distinct(blp_pyblp$firm_ids), "—",
    paste(sort(unique(blp_pyblp$firm_ids)), collapse = ", "), "\n")

# Save
write_csv(blp_pyblp, paste0(proc_path, "blp_airline_data_pyblp.csv"))
cat("\nSaved: data/processed/blp_airline_data_pyblp.csv\n")