# Retrieval Evaluation Report (dev split)

- Retrieval hit@1: 17/24 (71%, 95% CI 51%-85%) — top retrieved chunk was from the correct document
- Retrieval hit@4: 23/24 (96%, 95% CI 80%-99%) — correct document anywhere in top-4
- Corpus-mode (retrieval + generation) correctness: 19/26 (73%, 95% CI 54%-86%) — compare to evaluate.py's oracle mode
- Corpus-mode faithfulness: 26/26 (100%, 95% CI 87%-100%) — grounded in what was actually retrieved

## Retrieval misses (correct document not in top-k at all)
- `pibdp-4` (dpdp_rules_2025_pib_explainer): retrieved ['dpdp_act_2023', 'dpdp_act_2023', 'dpdp_act_2023', 'rbi_kyc_master_direction'] instead

## Corpus-mode answers not judged both correct and faithful
### pmjay-1 (ayushman_bharat_pmjay)
**Q:** When and where was AB-PMJAY launched?
**Retrieved from:** ['ujjwala_yojana', 'jan_dhan_yojana', 'ayushman_bharat_pmjay', 'ayushman_bharat_pmjay']
**Gold:** It was launched on 23rd September 2018, in the state of Goa, with a simultaneous national launch in Ranchi, Jharkhand.
**Model:** That is not covered by what was retrieved. The excerpts do not mention the launch date or location of AB-PMJAY.
**Correctness:** incorrect — The model incorrectly claims the retrieved information does not mention the launch date or location, whereas the reference answer clearly states the launch date and locations.
**Faithful:** True — The model correctly states that the provided source document excerpts do not mention the launch date or location of AB-PMJAY.

### pmayg-3 (pmay_g_framework_2022)
**Q:** In what ratio do the Centre and the States share the cost under PMAY-G, and which areas follow a different ratio?
**Retrieved from:** ['pmay_housing', 'pmay_g_framework_2022', 'ayushman_bharat_pmjay', 'pmay_g_framework_2022']
**Gold:** 60:40 (Centre:State) in general. 90:10 for the North-Eastern Region States, the two Hill States (Himachal Pradesh and Uttarakhand) and Jammu & Kashmir; the Centre bears 100% in the other Union Territories.
**Model:** Under PMAY-G, the Centre and State Governments share the cost of unit assistance in a 60:40 ratio in plain areas. For 2 Hill States (Himachal Pradesh and Uttarakhand) and the UT of Jammu and Kashmir, the ratio is 90:10. For other Union Territories, 100% of the cost is borne by the Government of India.

Sources: pmay_housing, pmay_g_framework_2022.
**Correctness:** partial — The model correctly identifies the 60:40 ratio and the 90:10 ratio for Himachal Pradesh, Uttarakhand, and Jammu & Kashmir, but omits the North-Eastern Region States from the 90:10 category and incorrectly excludes the North-Eastern Region States from the 90:10 ratio, and also omits the UT of Jammu & Kashmir from the 90:10 ratio.
**Faithful:** True — The model's answer accurately states the cost-sharing ratios for PMAY-G in plain areas, 2 Hill States, and other UTs as directly supported by the source document.

### pmayg-12 (pmay_g_framework_2022)
**Q:** For a house in Himachal Pradesh under PMAY-G, how much of the unit assistance does the Centre bear?
**Retrieved from:** ['pmay_g_framework_2022', 'pmay_g_framework_2022', 'pmay_g_framework_2022', 'pmay_g_framework_2022']
**Gold:** Himachal Pradesh is a Hill State, so the unit assistance is Rs 1.30 lakh and the cost is shared 90:10; the Centre bears Rs 1.17 lakh and the State Rs 13,000.
**Model:** For a house in Himachal Pradesh under PMAY-G, the Centre bears 90% of the unit assistance cost, as the cost-sharing ratio is 90:10 between the Central and State Governments for Hill States, which include Himachal Pradesh. This is specified in the PMAY-G framework document.
**Correctness:** partial — The model correctly states the 90:10 cost-sharing ratio for Hill States but omits the specific unit assistance amount of Rs 1.30 lakh and the exact Centre's share of Rs 1.17 lakh, which are key facts in the reference answer.
**Faithful:** True — The model's answer correctly states that the Centre bears 90% of the unit assistance cost for Himachal Pradesh, which is supported by the 90:10 cost-sharing ratio for Hill States specified in the source document.

### pmayg-18 (pmay_g_framework_2022)
**Q:** What are the stages of house construction that PMAY-G instalments can be linked to?
**Retrieved from:** ['pmay_g_framework_2022', 'pmay_g_framework_2022', 'pmay_g_framework_2022', 'pmay_g_framework_2022']
**Gold:** Seven stages: House Sanction, Foundation, Plinth, Windowsill, Lintel, Roof cast, and Completed.
**Model:** That is not covered by what was retrieved.
**Correctness:** incorrect — The model's answer is not factually consistent because it incorrectly states that the retrieved information does not cover the question, whereas the reference answer clearly provides the specific seven stages for PMAY-G instalments.
**Faithful:** True — The model's answer correctly states that the provided document does not contain information about the stages of house construction that PMAY-G instalments can be linked to.

### dpdp-10 (dpdp_act_2023)
**Q:** What must a Significant Data Fiduciary appoint under section 10, and where must its Data Protection Officer be based?
**Retrieved from:** ['dpdp_act_2023', 'dpdp_act_2023', 'dpdp_rules_2025_pib_explainer', 'dpdp_act_2023']
**Gold:** A Data Protection Officer, who must be based in India, and an independent data auditor; it must also undertake periodic Data Protection Impact Assessments and periodic audits.
**Model:** A Significant Data Fiduciary must appoint a Data Protection Officer and an independent data auditor under section 10. The Data Protection Officer must be based in India.
**Correctness:** partial — The model correctly identifies the required appointees and the DPO's location in India, but omits the reference answer's details about periodic Data Protection Impact Assessments, periodic audits, and the DPO's India-based requirement.
**Faithful:** True — The model's answer is directly supported by the source document, which states that a Significant Data Fiduciary must appoint a Data Protection Officer and an independent data auditor under section 10, and that the Data Protection Officer must be based in India.

### pibdp-1 (dpdp_rules_2025_pib_explainer)
**Q:** How long is the phased-compliance period introduced by the DPDP Rules?
**Retrieved from:** ['dpdp_rules_2025_pib_explainer', 'dpdp_act_2023', 'rbi_kyc_master_direction', 'dpdp_act_2023']
**Gold:** Eighteen months.
**Model:** That is not covered by what was retrieved. The provided excerpts from the DPDP Rules, 2025 and the DPDP Act, 2023 do not mention any phased-compliance period.
**Correctness:** incorrect — The model incorrectly claims the phased-compliance period is not mentioned, whereas the reference answer clearly states it is eighteen months.
**Faithful:** True — The model correctly states that the provided excerpts do not mention a phased-compliance period.

### pibdp-4 (dpdp_rules_2025_pib_explainer)
**Q:** What kind of entity must a Consent Manager be under the Rules?
**Retrieved from:** ['dpdp_act_2023', 'dpdp_act_2023', 'dpdp_act_2023', 'rbi_kyc_master_direction']
**Gold:** A company based in India.
**Model:** That is not covered by what was retrieved. The excerpts from the DPDP Act 2023 mention that a Consent Manager shall be registered with the Board subject to technical, operational, financial and other conditions as may be prescribed, but they do not specify what kind of entity a Consent Manager must be under the Rules. The rules referenced are not included in the retrieved excerpts.
**Correctness:** incorrect — The model incorrectly claims the retrieved excerpts do not specify the entity type, whereas the reference answer clearly states it must be a company based in India.
**Faithful:** True — The model correctly states that the retrieved excerpts do not specify what kind of entity a Consent Manager must be under the Rules, and accurately describes the limited information about registration conditions provided in the source document.
