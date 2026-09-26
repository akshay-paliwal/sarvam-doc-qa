# Evaluation Report

- Total questions: 30 (errored: 0)
- Correctness: 28 correct / 2 partial / 0 incorrect  (accuracy: 93%)
- Faithfulness: 30 faithful / 0 unfaithful (possible hallucination)  (faithfulness rate: 100%)

## Flagged for manual spot-check
Anything not judged both correct and faithful, plus any errors, is listed below for a human to review — the LLM judge can itself be wrong.

### pmk-4 (pm_kisan)
**Q:** Name two categories of people excluded from PM-KISAN.
**Gold:** Any two of: institutional landholders; current/former holders of constitutional posts or Ministers/MPs/MLAs/Mayors/District Panchayat Chairpersons; serving/retired government officers/employees (with some lower-level exceptions); pensioners with monthly pension Rs 10,000+ (with exceptions); income taxpayers in the last assessment year; registered practicing professionals (doctors, engineers, lawyers, chartered accountants, architects).
**Model:** Two categories of people excluded from PM-KISAN are:

1. **Institutional landholders**
2. **Farmer families with one or more members belonging to categories such as former or current holders of constitutional posts, former or current Ministers/MPs/MLAs/Mayors/Chairpersons of District Panchayats**
**Correctness:** partial — The model correctly identifies institutional landholders, but its second category incorrectly frames the exclusion as applying to the entire farmer family rather than to the individual holding the constitutional post or position.
**Faithful:** True — Both listed categories of excluded people are explicitly mentioned in the Eligibility section of the source document.

### pmjay-4 (ayushman_bharat_pmjay)
**Q:** What database is used to identify AB-PMJAY beneficiaries?
**Gold:** The Socio-Economic Caste Census (SECC) 2011 database, along with estimated existing RSBY beneficiary families not in the SECC database.
**Model:** The Socio-Economic Caste Census (SECC) 2011 database is used to identify AB-PMJAY beneficiaries.
**Correctness:** partial — The model correctly identifies the SECC 2011 database as the source but omits the additional detail about estimated existing RSBY beneficiary families not included in the SECC database.
**Faithful:** True — The model's answer accurately states that the Socio-Economic Caste Census (SECC) 2011 database is used to identify beneficiaries, which is directly supported by the source document.
