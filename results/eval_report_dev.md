# Evaluation Report (dev split)

- Questions: 26 (errored: 0); human-verified reference answers: 0/26
- **Warning:** some reference answers are not human-verified, so a wrong reference answer could be lowering (or flattering) these scores.
- Correctness: 23/26 (88%, 95% CI 71%-96%) [3 partial, 0 incorrect]
- Faithfulness: 26/26 (100%, 95% CI 87%-100%) [0 unfaithful = possible hallucination]

## By question type
| Type | n | Correct | Faithful |
|---|---|---|---|
| absent | 2 | 2/2 (100%, 95% CI 34%-100%) | 2/2 (100%, 95% CI 34%-100%) |
| false_premise | 1 | 1/1 (100%, 95% CI 21%-100%) | 1/1 (100%, 95% CI 21%-100%) |
| multi_hop | 2 | 0/2 (0%, 95% CI 0%-66%) | 2/2 (100%, 95% CI 34%-100%) |
| numeric | 10 | 10/10 (100%, 95% CI 72%-100%) | 10/10 (100%, 95% CI 72%-100%) |
| single_fact | 11 | 10/11 (91%, 95% CI 62%-98%) | 11/11 (100%, 95% CI 74%-100%) |
| tag: table | 1 | 1/1 (100%, 95% CI 21%-100%) | 1/1 (100%, 95% CI 21%-100%) |

## Flagged for manual spot-check
Anything not judged both correct and faithful, plus any errors, is listed below for a human to review — the LLM judge can itself be wrong.

### pmayg-12 (pmay_g_framework_2022, multi_hop)
**Q:** For a house in Himachal Pradesh under PMAY-G, how much of the unit assistance does the Centre bear?
**Gold:** Himachal Pradesh is a Hill State, so the unit assistance is Rs 1.30 lakh and the cost is shared 90:10; the Centre bears Rs 1.17 lakh and the State Rs 13,000.
**Model:** For a house in Himachal Pradesh under PMAY-G, the Centre bears 90% of the unit assistance, while the State bears 10%, as Himachal Pradesh is categorized as a Hill State. This is specified in the document under the "Sharing of the Scheme Cost" section (Chapter 3) and the "Key Features of PMAY-G" section (Chapter 2).
**Correctness:** partial — The model correctly identifies the 90:10 cost-sharing ratio for Himachal Pradesh as a Hill State but fails to mention the specific unit assistance amount of Rs 1.30 lakh and the exact central share of Rs 1.17 lakh mentioned in the reference.
**Faithful:** True — The model's answer is directly supported by the source document, which explicitly states that the cost sharing ratio is 90:10 for Hill States like Himachal Pradesh.

### dpdp-10 (dpdp_act_2023, single_fact)
**Q:** What must a Significant Data Fiduciary appoint under section 10, and where must its Data Protection Officer be based?
**Gold:** A Data Protection Officer, who must be based in India, and an independent data auditor; it must also undertake periodic Data Protection Impact Assessments and periodic audits.
**Model:** Under section 10, a Significant Data Fiduciary must appoint a Data Protection Officer who shall be based in India. The Data Protection Officer must also represent the Significant Data Fiduciary under the provisions of the Act, be responsible to the Board of Directors or similar governing body of the Significant Data Fiduciary, and serve as the point of contact for the grievance redressal mechanism. Additionally, a Significant Data Fiduciary must appoint an independent data auditor to carry out data audits to evaluate compliance with the Act.
**Correctness:** partial — The model correctly states that a Data Protection Officer based in India must be appointed, but it omits the mandatory independent data auditor and periodic Data Protection Impact Assessments/periodic audits required by the reference answer.
**Faithful:** True — The model's answer accurately states that a Significant Data Fiduciary must appoint a Data Protection Officer who must be based in India and other duties, and also correctly mentions the appointment of an independent data auditor, all of which are directly supported by section 10 of the source document.

### xdoc-2 (dpdp_act_2023, multi_hop)
**Q:** How many members will the Data Protection Board have, and what does the Act itself say about the Board's size?
**Gold:** The PIB explainer says the Board will consist of four members under the Rules. The Act itself does not fix a number: the Board consists of a Chairperson and such number of other Members as the Central Government notifies.
**Model:** The Data Protection Board will consist of a Chairperson and such number of other Members as the Central Government may notify. The Act itself does not specify a fixed number; it leaves the total size to be determined by the Central Government through notification.
**Correctness:** partial — The model correctly states the Act's position but omits the reference's specific mention that the PIB explainer says the Board will consist of four members under the Rules.
**Faithful:** True — The model's answer accurately reflects the source document's statement that the Board shall consist of a Chairperson and such number of other Members as the Central Government may notify, without specifying a fixed total number.
