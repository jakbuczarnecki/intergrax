# Reconciliation family, labelled set 2 (SIMULATED)
All suppliers, people, projects and amounts are invented. Author and labeller: sfx-label-agent-2.
Labels were reasoned by hand from the format definitions; a script checked form only (references, keys, decimals, products).
Written without sight of any rule pack or earlier set. 16 INVOICE_TO_ORDER, 16 TIME_TO_CONTRACT.

## Idea behind each case (an accountant's memory of messy books)
- c001 split deliveries, price on the limit; c002 invoice re-sent under a new number next to a standing repeat order
- c003 clean books that look doubled; c004 quantity tolerance and building-site short deliveries
- c005 credit notes, and a correction of a credit note; c006 empty order references
- c007 clean over-delivery and twin order lines; c008 period borders
- c009 very large unit values; c010 gaps in the data
- c011 mixed currencies; c012 many instalments against partial receipts
- c013 decimal quantities; c014 clean books after many repairs
- c015 billings outside any order; c016 a long monthly supplier run with few defects
- c017 ordinary month of time billing; c018 monthly caps and partly covered entries
- c019 clean: everything that looks unbilled is outside contract or cap; c020 hour and rate credits
- c021 rate change between contracts; c022 overlapping contracts
- c023 gaps in time data; c024 clean: gaps that cannot change anything
- c025 foreign currencies; c026 several people in one role under a cap
- c027 clean rebilling chains; c028 weekly invoices with a week missing
- c029 large rates, a contract starting mid-month; c030 clean: look-alike project codes
- c031 caps in two consecutive months; c032 clean: period and validity borders

## Doubts the format left, and the decision taken
1. quantity_tolerance has no unit: read as absolute units. TIME cases keep it "0".
2. UNDERBILLED_RATE tolerance: price_tolerance_percent of the contract rate.
3. Duplicate when receipts cover only part of the repeated quantity: avoided; every labelled repeat is wholly uncovered.
4. Price credit: its unit price is the reduction per unit over the credited quantity.
5. Invoice lines have no invoiced_on: they belong to the period by period_from and period_to.
6. Documents dated after the period correcting earlier ones: avoided.
7. Whether period_from/to limits which entries a line covers: assumed yes; cases are built so month-wide date order agrees.
8. A foreign-currency or incomplete-rate invoice line still covers its hours; only its money comparison is undecided.
9. Empty valid_to or monthly_hours_cap ("not known" or "none"): avoided.
10. A given order reference that does not exist, with no such item anywhere: NO_ORDER.
11. A repeat with an unknown price is undecided, not a duplicate with unknown amount.
