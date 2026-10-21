# Evaluation Report (dev split)

- Questions: 15 (errored: 0); human-verified reference answers: 0/15
- **Warning:** some reference answers are not human-verified, so a wrong reference answer could be lowering (or flattering) these scores.
- Correctness: 13/15 (87%, 95% CI 62%-96%) [2 partial, 0 incorrect]
- Faithfulness: 15/15 (100%, 95% CI 80%-100%) [0 unfaithful = possible hallucination]

## By question type
| Type | n | Correct | Faithful |
|---|---|---|---|
| absent | 1 | 1/1 (100%, 95% CI 21%-100%) | 1/1 (100%, 95% CI 21%-100%) |
| false_premise | 1 | 0/1 (0%, 95% CI 0%-79%) | 1/1 (100%, 95% CI 21%-100%) |
| multi_hop | 1 | 1/1 (100%, 95% CI 21%-100%) | 1/1 (100%, 95% CI 21%-100%) |
| numeric | 4 | 4/4 (100%, 95% CI 51%-100%) | 4/4 (100%, 95% CI 51%-100%) |
| single_fact | 8 | 7/8 (88%, 95% CI 53%-98%) | 8/8 (100%, 95% CI 68%-100%) |

## Flagged for manual spot-check
Anything not judged both correct and faithful, plus any errors, is listed below for a human to review — the LLM judge can itself be wrong.

### pmayg-17 (pmay_g_framework_2022, false_premise)
**Q:** Since contractors build most PMAY-G houses, how are the contractors paid their instalments?
**Gold:** The premise is false: no contractor should be engaged. The beneficiary builds the house or has it built under their supervision, and instalments are released to the beneficiary's account.
**Model:** That's not covered in this document. The document explicitly states that contractors should not be engaged by the State for construction of houses under PMAY-G, and that the house should be constructed by the beneficiary himself/herself or under their supervision (Chapter 5, Section 5.5). Therefore, there is no information provided about how contractors are paid their instalments.
**Correctness:** partial — The model correctly states that contractors should not be engaged, but incorrectly concludes that the answer is not in the document, whereas the reference answer provides the factual explanation that instalments are released to the beneficiary's account instead.
**Faithful:** True — The model correctly states that contractors are not engaged under PMAY-G and therefore no information about contractor payments is provided in the document.

### pmayg-18 (pmay_g_framework_2022, single_fact)
**Q:** What are the stages of house construction that PMAY-G instalments can be linked to?
**Gold:** Seven stages: House Sanction, Foundation, Plinth, Windowsill, Lintel, Roof cast, and Completed.
**Model:** Based on the document, the stages of house construction that PMAY-G instalments can be linked to are:

1. **Foundation**
2. **Plinth**
3. **Windowsill**
4. **Lintel**
5. **Roof cast**
6. **Completed**

Additionally, the first instalment must be paid at the time of **House Sanction**, and the second instalment should be mapped to either **Foundation** or **Plinth Level**, while the third instalment should be mapped to either **Windowsill**, **Lintel**, or **Roof cast Level**.
**Correctness:** partial — The model lists six stages instead of the seven explicitly stated in the reference answer, but it correctly identifies the core construction stages and accurately describes the instalment mapping details.
**Faithful:** True — The model's answer accurately lists the construction stages from the document and correctly specifies the mapping of the first, second, and third instalments to those stages.
