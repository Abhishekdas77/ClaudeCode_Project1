"""Source text for the SYNTHETIC SAMPLE corpus.

Everything here is invented for benchmarking. Acts, rules, circulars, section
numbers, rates and parties are fictional (suffixes like SITA/SKMD/SPMLA/SCA/
SFEMA mark the synthetic statutes). Real authority names (CBDT, RBI, FIU) are
used only so entity-normalisation and synonym handling can be exercised.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BANNER_DISPLAY = "SYNTHETIC SAMPLE – for benchmarking only"


@dataclass(frozen=True)
class Doc:
    """One synthetic document: ``sections`` are (label, heading, body)."""

    doc_id: str
    kind: str  # pdf | docx | json
    practice_area: str  # tax | grc | deal
    title: str
    meta: str
    sections: list[tuple[str, str, str]] = field(default_factory=list)

    @property
    def filename(self) -> str:
        return f"{self.doc_id}.{self.kind}"


# --------------------------------------------------------------------- TAX
GST = Doc(
    "SAMPLE_tax_gst_einvoicing_circular", "pdf", "tax",
    "Circular No. SYN-GST-CIRC-03/2025 - E-Invoicing Applicability",
    "Issued by: Central GST Authority (CGA), also called the GST Department. Date: 15 December 2025.",
    [
        ("Para 1", "Background",
         "Rule 48A of the Synthetic GST Rules, 2025 (SGST-R) requires every registered person whose "
         "aggregate turnover exceeds the notified threshold to issue e-invoices carrying an Invoice "
         "Reference Number (IRN). The threshold currently notified is INR 10 crore."),
        ("Para 2", "Revised threshold",
         "With effect from 1 April 2026, the e-invoicing threshold under Rule 48A is reduced from INR 10 "
         "crore to INR 5 crore of aggregate turnover in any preceding financial year from 2023-24 onwards. "
         "This is a prospective amendment; invoices issued before 1 April 2026 are not affected."),
        ("Para 3", "Exemptions",
         "Government departments and local authorities are exempt from e-invoicing under Rule 48A(3). "
         "Registered persons below the threshold may opt in voluntarily."),
        ("Para 4", "Non-compliance",
         "An invoice issued without a valid IRN by a person covered by Rule 48A is not treated as a valid "
         "tax invoice and input tax credit is denied to the recipient. Under Rule 48B, the Central GST "
         "Authority may levy a penalty of INR 10,000 per non-compliant invoice."),
        ("Para 5", "Reporting timeline",
         "Registered persons with aggregate turnover of INR 100 crore or more must report each invoice to "
         "the Invoice Registration Portal within 30 days of the invoice date."),
        ("Para 6", "Interaction with TDS",
         "Deductors required to deduct tax under Section 143A of the SITA on payments for digital services "
         "must verify that the supplier invoice carries a valid IRN before the deduction certificate is issued."),
    ],
)

CBDT = Doc(
    "SAMPLE_tax_cbdt_circular_tds", "pdf", "tax",
    "Circular No. SYN-CBDT-07/2025 - TDS on Digital Services and Intra-Group Services",
    "Issued by: Central Board of Direct Taxes (CBDT), Income Tax Department. Date: 20 December 2025.",
    [
        ("Para 1", "Purpose",
         "This circular is issued by the Central Board of Direct Taxes (CBDT), the apex body of the Income "
         "Tax Department, under Section 119A of the SITA. It binds all officers of the Income Tax Department."),
        ("Para 2", "Amendment to Section 143A",
         "Section 143A of the SITA is amended so that the rate of tax deducted at source on payments to "
         "non-residents for digital services is reduced from 2% to 1% with effect from 1 April 2026. The "
         "amendment is prospective and does not apply to payments made before 1 April 2026."),
        ("Para 3", "Clarification on Section 92Q",
         "It is clarified that under Section 92Q of the SITA, intra-group services charged with a mark-up "
         "not exceeding 5% are deemed to be at arm's length. This clarification is retrospective and applies "
         "from 1 April 2022."),
        ("Para 4", "Threshold",
         "The threshold of INR 8 lakh of aggregate annual payments to a single payee, above which Section "
         "143A applies, remains unchanged."),
        ("Para 5", "Consequences of default",
         "A deductor who fails to deduct tax under Section 143A is liable to a penalty under Section 270B "
         "equal to 100% of the tax not deducted, together with interest at 1.5% per month. The Tax Authority "
         "may initiate proceedings within 6 years of the end of the relevant financial year."),
        ("Para 6", "Compliance",
         "Deductors must file Form 26QZ within 15 days of the end of each quarter."),
        ("Para 7", "Supersession",
         "This circular supersedes Circular No. SYN-CBDT-02/2023 to the extent it prescribes the 2% rate."),
    ],
)

SITA = Doc(
    "SAMPLE_tax_sita_extracts", "docx", "tax",
    "Income Tax Act (Synthetic Sample Edition) - SITA - Extracts",
    "Fictional statute extracts. Section numbers and content are invented.",
    [
        ("Section 2(1)(z)", "Definitions",
         "'Tax Authority' means the Income Tax Department acting through the Central Board of Direct Taxes "
         "(CBDT). 'Deductor' means a person required to deduct tax at source."),
        ("Section 119A", "Circulars by the CBDT",
         "The CBDT may issue circulars, orders and instructions for the proper administration of this Act. "
         "Circulars issued under this section are binding on all officers of the Income Tax Department but "
         "not on the taxpayer."),
        ("Section 143A", "TDS on digital services",
         "Every person making a payment to a non-resident for digital services shall deduct tax at source at "
         "the rate of 2% where aggregate payments to that payee exceed INR 8 lakh in a financial year. The "
         "rate may be varied by the CBDT by circular with prospective effect."),
        ("Section 92Q", "Safe harbour for intra-group services",
         "The price of intra-group services shall be deemed to be at arm's length where the mark-up does not "
         "exceed the rate notified by the CBDT, being 5% unless otherwise notified."),
        ("Section 270B", "Penalty for failure to deduct tax",
         "Where a deductor fails to deduct tax as required under Section 143A, the Tax Authority may impose a "
         "penalty equal to 100% of the tax not deducted."),
        ("Section 270C", "Penalty for under-reporting",
         "Where a taxpayer under-reports income, a penalty of 50% of the tax payable on the under-reported "
         "income applies. Where the under-reporting results from misreporting, the penalty is 200% of that tax."),
    ],
)

RATE_ROWS: list[dict] = [
    dict(row_id="RT-01", description="TDS on digital services payments to non-residents (original rate)",
         rate_percent=2.0, threshold_inr=800000, effective_from="2024-04-01", effective_to="2026-03-31",
         source="Section 143A"),
    dict(row_id="RT-02", description="TDS on digital services payments to non-residents (revised rate)",
         rate_percent=1.0, threshold_inr=800000, effective_from="2026-04-01", effective_to=None,
         source="Circular SYN-CBDT-07/2025"),
    dict(row_id="RT-03", description="Penalty for failure to deduct tax",
         rate_percent=100.0, basis="tax not deducted", source="Section 270B"),
    dict(row_id="RT-04", description="Penalty for under-reporting of income",
         rate_percent=50.0, basis="tax on under-reported income", source="Section 270C"),
    dict(row_id="RT-05", description="Penalty for misreporting of income",
         rate_percent=200.0, basis="tax on misreported income", source="Section 270C"),
    dict(row_id="RT-06", description="Interest on failure to deduct tax",
         rate_percent=1.5, basis="per month", source="Circular SYN-CBDT-07/2025"),
    dict(row_id="RT-07", description="Safe harbour mark-up for intra-group services",
         rate_percent=5.0, effective_from="2022-04-01", source="Section 92Q"),
    dict(row_id="RT-08", description="E-invoicing turnover threshold (original)",
         threshold_inr=100000000, effective_to="2026-03-31", source="Rule 48A"),
    dict(row_id="RT-09", description="E-invoicing turnover threshold (revised)",
         threshold_inr=50000000, effective_from="2026-04-01", source="Circular SYN-GST-CIRC-03/2025"),
    dict(row_id="RT-10", description="Penalty per invoice without IRN",
         penalty_inr=10000, basis="per invoice", source="Rule 48B"),
]

RATES = Doc(
    "SAMPLE_tax_rate_table", "json", "tax",
    "Synthetic tax rate and threshold table",
    "Machine-readable rate table; every row is invented.",
    [(r["row_id"], r["description"], "") for r in RATE_ROWS],
)

# --------------------------------------------------------------------- GRC
SKMD = Doc(
    "SAMPLE_grc_kyc_master_direction", "pdf", "grc",
    "Synthetic KYC Master Direction (SKMD)",
    "Issued by: Reserve Bank of India (RBI), the Regulator. Applies to Regulated Entities (REs).",
    [
        ("Para 3", "Customer due diligence",
         "Regulated Entities (REs) shall carry out Customer Due Diligence (CDD) at the time of onboarding and "
         "shall obtain an officially valid document and a recent photograph from every individual customer."),
        ("Para 8", "Risk categorisation and periodic updation",
         "REs shall categorise customers as low, medium or high risk. KYC records must be updated at least "
         "every 2 years for high-risk customers, every 8 years for medium-risk customers and every 10 years "
         "for low-risk customers."),
        ("Para 14", "Enhanced due diligence",
         "For high-risk customers and Politically Exposed Persons (PEPs), REs shall apply Enhanced Due "
         "Diligence (EDD), including source-of-funds verification, and shall obtain senior management "
         "approval before establishing or continuing the relationship."),
        ("Para 18", "Beneficial ownership",
         "Where the customer is a company, the RE shall identify every natural person who owns or controls "
         "15% or more of the shares or capital as a beneficial owner."),
        ("Para 22", "Record retention",
         "REs shall retain KYC records and transaction records for 5 years after the business relationship "
         "has ended."),
        ("Para 25", "Suspicious transaction reporting",
         "REs shall file a Suspicious Transaction Report (STR) with the Financial Intelligence Unit (FIU) "
         "within 7 days of arriving at a conclusion that a transaction is suspicious."),
        ("Para 27", "Penalties",
         "Non-compliance with this Master Direction may attract a monetary penalty of up to INR 25 lakh per "
         "instance imposed by the Regulator, in addition to penalties under the SPMLA."),
    ],
)

SPMLA = Doc(
    "SAMPLE_grc_spmla_extracts", "pdf", "grc",
    "Synthetic Prevention of Money Laundering Act (SPMLA) - Extracts",
    "Fictional statute extracts. Section numbers and content are invented.",
    [
        ("Section 3", "Offence of money laundering",
         "Whoever engages in money laundering shall be punishable with rigorous imprisonment for a term of "
         "not less than 3 years and up to 7 years and a fine."),
        ("Section 12", "Obligations of reporting entities",
         "Every reporting entity shall maintain records of transactions and shall furnish information on "
         "suspicious transactions to the Financial Intelligence Unit (FIU), also called the Director, FIU."),
        ("Section 13", "Penalty for failure",
         "Where a reporting entity fails to comply with Section 12, the Director, FIU may impose a penalty "
         "of not less than INR 10,000 and not more than INR 1 lakh for each failure."),
        ("Section 14", "Good faith reporting",
         "No civil or criminal proceedings lie against a reporting entity or its officers for furnishing "
         "information in good faith under Section 12."),
        ("Section 16", "Cash transactions",
         "All cash transactions exceeding INR 10 lakh in a single month shall be reported to the FIU by the "
         "15th day of the succeeding month."),
    ],
)

SOP = Doc(
    "SAMPLE_grc_internal_audit_sop", "docx", "grc",
    "SOP-IA-07 - Internal Audit of KYC and AML Controls",
    "Owner: Head of Internal Audit. Reports to: Audit Committee.",
    [
        ("Section 1", "Purpose and scope",
         "This SOP defines how Internal Audit tests KYC and anti-money-laundering controls of the bank and "
         "reports results to the Audit Committee."),
        ("Section 3.1", "Control IA-KYC-04",
         "Control IA-KYC-04: quarterly sample testing of high-risk customer files for Enhanced Due Diligence "
         "evidence. Maps to SKMD Paragraph 14."),
        ("Section 3.2", "Control IA-KYC-06",
         "Control IA-KYC-06: test that every Suspicious Transaction Report was filed within 7 days. Maps to "
         "SKMD Paragraph 25."),
        ("Section 3.3", "Control IA-KYC-09",
         "Control IA-KYC-09: test that KYC records are retained for 5 years after the relationship ends. "
         "Maps to SKMD Paragraph 22."),
        ("Section 3.4", "Control IA-KYC-11",
         "Control IA-KYC-11: test beneficial owner identification at the 15% ownership threshold. Maps to "
         "SKMD Paragraph 18."),
        ("Section 5", "Sampling",
         "Internal Audit shall sample 10% of high-risk customer files each quarter, subject to a minimum of "
         "25 files."),
        ("Section 6", "Escalation",
         "Exceptions rated Critical shall be reported to the Audit Committee within 5 business days. An "
         "exception is Critical if a Suspicious Transaction Report was filed late or if a Politically Exposed "
         "Person was onboarded without senior management approval."),
        ("Section 7", "Penalty exposure",
         "A late STR may attract a penalty under Section 13 of the SPMLA from the Director, FIU and monetary "
         "action by the RBI under Paragraph 27 of the SKMD. Exposure must be stated in the audit finding."),
    ],
)

OUT = Doc(
    "SAMPLE_grc_third_party_risk_circular", "pdf", "grc",
    "Circular No. SYN-RBI-OUT-02/2025 - Outsourcing and Third-Party Risk",
    "Issued by: Reserve Bank of India (RBI), the Regulator. Date: 10 November 2025.",
    [
        ("Para 2", "Critical outsourcing",
         "An outsourced arrangement is critical if a failure of the service provider would impair services "
         "to customers for more than 24 hours."),
        ("Para 4", "Board approval",
         "Critical outsourcing arrangements require prior approval of the Board of the RE and a documented "
         "exit plan."),
        ("Para 5", "Audit rights",
         "Every outsourcing contract shall grant the RE and the Regulator the right to audit the service "
         "provider."),
        ("Para 6", "Incident reporting",
         "REs shall report a cyber incident at a critical service provider to the Regulator within 6 hours "
         "of becoming aware of it."),
        ("Para 7", "KYC outsourcing",
         "Where KYC activities are outsourced, ultimate responsibility remains with the RE under Paragraph 3 "
         "of the SKMD."),
        ("Para 8", "Penalty",
         "Non-compliance may attract a penalty of up to INR 50 lakh imposed by the RBI."),
    ],
)

# -------------------------------------------------------------------- DEAL
SPA = Doc(
    "SAMPLE_deal_mock_spa", "pdf", "deal",
    "Share Purchase Agreement (Mock) - Project Orion",
    "Parties: Zenith Holdings Private Limited (Buyer) and the promoters of Orion Components Private Limited (Sellers).",
    [
        ("Clause 1.1", "Definitions",
         "'Buyer' means Zenith Holdings Private Limited. 'Target' means Orion Components Private Limited. "
         "'Sellers' means the promoters of the Target. 'Tax Authority' has the meaning given in Section "
         "2(1)(z) of the SITA, being the Income Tax Department."),
        ("Clause 2.1", "Purchase Price",
         "The Purchase Price for 100% of the shares of the Target is INR 480 crore, of which 10% (INR 48 "
         "crore) shall be held in escrow for 18 months after Closing."),
        ("Clause 2.2", "Part consideration in shares",
         "Part of the consideration, being INR 96 crore, shall be discharged by preferential allotment of "
         "shares of the Buyer to the Sellers, subject to Section 62S of the SCA."),
        ("Clause 9.1", "General indemnity",
         "The Sellers shall indemnify the Buyer against all Losses arising from any breach of the warranties "
         "given in Schedule 3."),
        ("Clause 9.2", "Tax indemnity",
         "The Sellers shall indemnify the Buyer against all Losses arising from any pre-Closing tax liability "
         "of the Target, including any liability arising from failure to deduct tax under Section 143A of the "
         "SITA, as that section may be amended by any circular issued by the CBDT from time to time."),
        ("Clause 9.4", "Basket",
         "The Sellers shall not be liable for any claim under Clause 9.1 until aggregate Losses exceed INR 2 "
         "crore (the Basket), after which the Sellers are liable for the full amount. The Basket does not "
         "apply to claims under Clause 9.2."),
        ("Clause 9.5", "Cap on liability",
         "The aggregate liability of the Sellers under Clause 9.1 shall not exceed INR 72 crore, being 15% of "
         "the Purchase Price. Liability under Clause 9.2 and for breach of fundamental warranties is capped "
         "at 100% of the Purchase Price."),
        ("Clause 9.6", "Survival",
         "Claims under Clause 9.1 must be notified within 24 months after Closing. Claims under Clause 9.2 "
         "may be notified within 6 years after Closing."),
        ("Clause 11.1", "Conditions precedent",
         "Closing is conditional on (a) the approval of the Buyer's shareholders under Section 62S of the "
         "SCA, and (b) filing of the reporting required under Section 7S of the SFEMA."),
        ("Clause 11.3", "Material Adverse Change",
         "'Material Adverse Change' means any event, change or effect that (a) reduces the Target's "
         "consolidated EBITDA for the last twelve months by more than 20%, or (b) results in the loss of any "
         "licence material to the business of the Target. A change in Applicable Tax Law, including any "
         "amendment to Section 143A of the SITA, is a Material Adverse Change only if it increases the "
         "Target's annual tax cost by more than INR 5 crore. General economic or market changes are excluded."),
        ("Clause 12.2", "Termination",
         "If a Material Adverse Change occurs before Closing, the Buyer may terminate this Agreement by "
         "written notice. The long-stop date is 31 March 2027."),
        ("Clause 14", "Governing law",
         "This Agreement is governed by the laws of India. Disputes shall be resolved by arbitration seated "
         "in Mumbai."),
    ],
)

SCA = Doc(
    "SAMPLE_deal_companies_act_notes", "docx", "deal",
    "Synthetic Companies Act (SCA) - Advisory Notes",
    "Fictional statute extracts and advisory notes. Section numbers and content are invented.",
    [
        ("Section 62S", "Preferential allotment",
         "A company may issue shares on a preferential basis only if authorised by a special resolution, "
         "which requires approval by at least 75% of votes cast, and the issue price is determined by a "
         "registered valuer."),
        ("Section 42S", "Private placement",
         "A private placement offer may be made to not more than 200 persons in a financial year."),
        ("Section 188S", "Related-party transactions",
         "A related-party transaction requires prior Board approval and, where it exceeds 10% of turnover, "
         "approval by an ordinary resolution of members."),
        ("Note N-1", "Application to Project Orion",
         "In the Zenith-Orion transaction, the INR 96 crore share-based consideration under Clause 2.2 of "
         "the SPA requires a special resolution of Zenith shareholders under Section 62S. The Orion factory "
         "lease with a promoter entity needs approval under Section 188S."),
    ],
)

FEMA = Doc(
    "SAMPLE_deal_fema_notes", "pdf", "deal",
    "Synthetic Foreign Exchange Management Act (SFEMA) - Notes",
    "Fictional statute extracts and advisory notes. Section numbers and content are invented.",
    [
        ("Section 4S", "Automatic route",
         "Foreign investment in component manufacturing is permitted under the automatic route up to 100% "
         "without prior government approval."),
        ("Section 6S", "Pricing guidelines",
         "The price of shares acquired by a non-resident from a resident shall not be less than the fair "
         "value determined by a merchant banker or chartered accountant."),
        ("Section 7S", "Reporting",
         "The receiving entity shall file the foreign inward remittance report within 30 days of receipt of "
         "funds."),
        ("Section 9S", "Contravention",
         "Contravention of the pricing or reporting requirements may attract a penalty of up to 3 times the "
         "sum involved."),
        ("Section 10S", "KYC of remitters",
         "The authorised dealer bank shall complete KYC on the remitting investor in accordance with "
         "Paragraphs 3 and 18 of the SKMD before processing the inward remittance."),
        ("Note F-1", "Application to Project Orion",
         "Zenith Holdings is funded by its Singapore parent Nordvik Capital, so the INR 384 crore cash "
         "consideration is an inward remittance."),
    ],
)

DD = Doc(
    "SAMPLE_deal_due_diligence_memo", "docx", "deal",
    "Due Diligence Findings Memo - Project Orion",
    "Prepared for: Zenith Holdings board. Subject: Orion Components Private Limited.",
    [
        ("Finding F-1", "Un-deducted TDS on cloud payments",
         "Orion paid INR 22 crore to non-resident cloud service providers in FY 2024-25 without deducting tax "
         "under Section 143A of the SITA. At the then-applicable rate of 2%, tax not deducted is INR 0.44 "
         "crore. Adding a penalty under Section 270B of 100% (INR 0.44 crore) and interest at 1.5% per month "
         "for 12 months (INR 0.08 crore), the estimated exposure is approximately INR 0.96 crore."),
        ("Finding F-2", "Recoverability",
         "Because the exposure of INR 0.96 crore is below the INR 2 crore Basket, it would not be recoverable "
         "under Clause 9.1, but it is recoverable in full under the Clause 9.2 tax indemnity, to which the "
         "Basket does not apply."),
        ("Finding F-3", "Customer concentration",
         "Helios Motors contributes 35% of Orion revenue and holds a termination right on change of control. "
         "Loss of this customer could reduce EBITDA by more than 20%, which would amount to a Material "
         "Adverse Change under Clause 11.3."),
        ("Finding F-4", "CBDT circular impact",
         "Circular SYN-CBDT-07/2025 reduces the Section 143A rate to 1% from 1 April 2026. This reduces "
         "Orion's future withholding cost and is not a Material Adverse Change, as it does not increase the "
         "annual tax cost."),
        ("Finding F-5", "Related-party lease",
         "The factory lease from a promoter entity is a related-party transaction requiring approval under "
         "Section 188S of the SCA."),
        ("Recommendation R-1", "Specific indemnity",
         "Obtain a specific indemnity for the Section 143A exposure and hold back INR 1 crore in escrow."),
    ],
)

ALL_DOCS: list[Doc] = [GST, CBDT, SITA, RATES, SKMD, SPMLA, SOP, OUT, SPA, SCA, FEMA, DD]
DOCS_BY_ID: dict[str, Doc] = {d.doc_id: d for d in ALL_DOCS}
