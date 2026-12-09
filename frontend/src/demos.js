// Three made-up demo claims. The partner IDs (DEMO-01 ...) are fake on purpose: no real outlet or claim
// appears in this repo, so outlet-history reasons cannot show for these examples.
export const DEMOS = [
  {
    label: 'Red flags',
    hint: 'Costly claim, near the price of a new unit, many earlier claims, no photo, no inspection',
    claim: {
      claim_id: 'DEMO-CLAIM-1', submitted_at: '2026-08-14T11:20', partner_id: 'DEMO-01', sku: 'KH-RV-01',
      product_serial: 'KH-482913570', days_since_purchase: 356, claim_amount_inr: 16900, photo_attached: 'N',
      partner_inspected: 'N', claim_description: 'motor not running', inspector_note: '', customer_prior_claims: 5,
    },
  },
  {
    label: 'Looks genuine',
    hint: 'Inspected, photo attached, first claim, ordinary amount',
    claim: {
      claim_id: 'DEMO-CLAIM-2', submitted_at: '2026-08-14T11:25', partner_id: 'DEMO-02', sku: 'KH-MG-02',
      product_serial: 'KH583920174', days_since_purchase: 210, claim_amount_inr: 2850, photo_attached: 'Y',
      partner_inspected: 'Y', claim_description: 'motor not running',
      inspector_note: 'Motor winding failure confirmed', customer_prior_claims: 0,
    },
  },
  {
    label: 'Borderline',
    hint: 'Rs 1,995, just under the auto-approval limit, no photo, oddly typed serial',
    claim: {
      claim_id: 'DEMO-CLAIM-3', submitted_at: '2026-08-14T11:30', partner_id: 'DEMO-03', sku: 'KH-AF-01',
      product_serial: 'KH-583920174', days_since_purchase: 200, claim_amount_inr: 1995, photo_attached: 'N',
      partner_inspected: 'N', claim_description: 'display not working', inspector_note: '', customer_prior_claims: 2,
    },
  },
]

export const EMPTY = {
  claim_id: '', submitted_at: '', partner_id: '', sku: '', product_serial: '', days_since_purchase: '',
  claim_amount_inr: '', photo_attached: 'N', partner_inspected: 'N', claim_description: '', inspector_note: '',
  customer_prior_claims: 0,
}
