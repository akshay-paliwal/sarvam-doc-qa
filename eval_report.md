# Evaluation Report

- Total questions: 15 (errored: 0)
- Correctness: 13 correct / 2 partial / 0 incorrect  (accuracy: 87%)
- Faithfulness: 15 faithful / 0 unfaithful (possible hallucination)  (faithfulness rate: 100%)

## Flagged for manual spot-check
Anything not judged both correct and faithful, plus any errors, is listed below for a human to review — the LLM judge can itself be wrong.

### pmk-4 (pm_kisan)
**Q:** Name two categories of people excluded from PM-KISAN.
**Gold:** Any two of: institutional landholders; current/former holders of constitutional posts or Ministers/MPs/MLAs/Mayors/District Panchayat Chairpersons; serving/retired government officers/employees (with some lower-level exceptions); pensioners with monthly pension Rs 10,000+ (with exceptions); income taxpayers in the last assessment year; registered practicing professionals (doctors, engineers, lawyers, chartered accountants, architects).
**Model:** Two categories of people excluded from PM-KISAN are:

1. **Institutional landholders**
2. **Farmer families with one or more members belonging to categories such as former or current holders of constitutional posts, former or current Ministers/MPs/MLAs/Mayors/Chairpersons of District Panchayats**
**Correctness:** partial — The model correctly identifies institutional landholders as excluded but misrepresents the second category by framing it as a 'farmer family' exclusion rather than explicitly stating that holders of constitutional posts, Ministers, MPs, MLAs, Mayors, and District Panchayat Chairpersons are excluded as individuals.
**Faithful:** True — Both categories listed in the model's answer are explicitly mentioned in the source document under the 'Eligibility' section as excluded categories.

### pmjay-4 (ayushman_bharat_pmjay)
**Q:** What database is used to identify AB-PMJAY beneficiaries?
**Gold:** The Socio-Economic Caste Census (SECC) 2011 database, along with estimated existing RSBY beneficiary families not in the SECC database.
**Model:** The Socio-Economic Caste Census (SECC) 2011 database is used to identify AB-PMJAY beneficiaries. Patients who have a PM-JAY Ayushman card or a Ration card as per SECC data are eligible for the scheme.
**Correctness:** partial — The model correctly identifies the SECC 2011 database but omits the important detail about estimated existing RSBY beneficiary families not in the SECC database that is included in the reference answer.
**Faithful:** True — The model's answer directly extracts the database used for beneficiary identification and the eligibility criteria from the source document without adding any unsupported claims.
