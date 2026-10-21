# Retrieval Evaluation Report (dev split)

- Retrieval hit@1: 9/14 (64%, 95% CI 39%-84%) — top retrieved chunk was from the correct document
- Retrieval hit@4: 14/14 (100%, 95% CI 78%-100%) — correct document anywhere in top-4
- Corpus-mode (retrieval + generation) correctness: 11/15 (73%, 95% CI 48%-89%) — compare to evaluate.py's oracle mode
- Corpus-mode faithfulness: 14/15 (93%, 95% CI 70%-99%) — grounded in what was actually retrieved

## Retrieval misses (correct document not in top-k at all)
None.

## Corpus-mode answers not judged both correct and faithful
### pmjay-1 (ayushman_bharat_pmjay)
**Q:** When and where was AB-PMJAY launched?
**Retrieved from:** ['ujjwala_yojana', 'jan_dhan_yojana', 'ayushman_bharat_pmjay', 'ayushman_bharat_pmjay']
**Gold:** It was launched on 23rd September 2018, in the state of Goa, with a simultaneous national launch in Ranchi, Jharkhand.
**Model:** That is not covered by what was retrieved.
**Correctness:** incorrect — The model's answer states that the information is not covered by what was retrieved, which contradicts the reference answer's specific factual details about the launch date, location, and state.
**Faithful:** True — The model correctly stated that the launch details of AB-PMJAY are not covered by the provided source document, which only contains information about the scheme's objectives and salient features.

### pmayg-3 (pmay_g_framework_2022)
**Q:** In what ratio do the Centre and the States share the cost under PMAY-G, and which areas follow a different ratio?
**Retrieved from:** ['pmay_housing', 'pmay_g_framework_2022', 'ayushman_bharat_pmjay', 'pmay_g_framework_2022']
**Gold:** 60:40 (Centre:State) in general. 90:10 for the North-Eastern Region States, the two Hill States (Himachal Pradesh and Uttarakhand) and Jammu & Kashmir; the Centre bears 100% in the other Union Territories.
**Model:** Under PMAY-G, the Centre and States share the cost in a 60:40 ratio in plain areas. The following areas follow a different ratio:
- Hill States (specifically Himachal Pradesh and Uttarakhand) and the Union Territory of Jammu and Kashmir: 90:10
- Other Union Territories: 100% cost is borne by the Government of India.
- Hilly/North-Eastern/Union Territory areas: different ratios apply (specific percentages not detailed in the provided excerpts).

Source: pmay_g_framework_2022
**Correctness:** partial — The model correctly identifies the 60:40 ratio and the 90:10 ratio for hill states and J&K, but it incorrectly excludes the North-Eastern Region States from the 90:10 ratio and vaguely groups them with other UTs, while also misclassifying J&K as a Union Territory.
**Faithful:** True — The model's answer accurately reflects the 60:40 cost sharing ratio for plain areas, the 90:10 ratio for Himachal Pradesh, Uttarakhand, and Jammu and Kashmir, and the 100% central funding for other Union Territories as stated in the source document.

### pmayg-12 (pmay_g_framework_2022)
**Q:** For a house in Himachal Pradesh under PMAY-G, how much of the unit assistance does the Centre bear?
**Retrieved from:** ['pmay_g_framework_2022', 'pmay_g_framework_2022', 'pmay_g_framework_2022', 'pmay_g_framework_2022']
**Gold:** Himachal Pradesh is a Hill State, so the unit assistance is Rs 1.30 lakh and the cost is shared 90:10; the Centre bears Rs 1.17 lakh and the State Rs 13,000.
**Model:** For a house in Himachal Pradesh under PMAY-G, the Centre bears 90% of the unit assistance cost, with the remaining 10% borne by the State Government. This is because Himachal Pradesh is classified as a Hill State/UT, and the cost-sharing ratio for Hill States/UTs is 90:10 between the Central and State Governments. This information is from the PMAY-G Framework 2022.
**Correctness:** partial — The model correctly identifies the 90:10 cost-sharing ratio for hill states but fails to mention the actual rupee amounts (Rs 1.30 lakh total, Rs 1.17 lakh by Centre and Rs 13,000 by State) stated in the reference answer.
**Faithful:** True — The model's answer correctly states the 90:10 cost-sharing ratio for Hill States/UTs like Himachal Pradesh, which is directly supported by the source document.

### pmayg-18 (pmay_g_framework_2022)
**Q:** What are the stages of house construction that PMAY-G instalments can be linked to?
**Retrieved from:** ['pmay_g_framework_2022', 'pmay_g_framework_2022', 'pmay_g_framework_2022', 'pmay_g_framework_2022']
**Gold:** Seven stages: House Sanction, Foundation, Plinth, Windowsill, Lintel, Roof cast, and Completed.
**Model:** That is not covered by what was retrieved.
**Correctness:** incorrect — The model's answer claims the information is not covered, but the reference answer explicitly lists the seven stages of house construction that PMAY-G instalments can be linked to.
**Faithful:** False — The model's answer states that the information is not covered by the retrieved document, which is not a claim supported by the document but rather a rejection of the query.
