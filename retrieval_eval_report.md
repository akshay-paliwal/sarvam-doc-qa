# Retrieval Evaluation Report

- Retrieval hit@1: 28/30 (93%) — top retrieved chunk was from the correct document
- Retrieval hit@4: 30/30 (100%) — correct document appeared anywhere in top-4
- Corpus-mode (retrieval + generation) accuracy: 26/30 (87%) — compare to evaluate.py's oracle-mode accuracy
- Corpus-mode faithfulness: 28/30 (93%) — grounded in what was actually retrieved

## Retrieval misses (correct document not in top-k at all)
None.

## Corpus-mode answers not judged both correct and faithful
### pmk-4 (pm_kisan)
**Q:** Name two categories of people excluded from PM-KISAN.
**Retrieved from:** ['pm_kisan', 'pm_kisan', 'mgnrega', 'pm_kisan']
**Gold:** Any two of: institutional landholders; current/former holders of constitutional posts or Ministers/MPs/MLAs/Mayors/District Panchayat Chairpersons; serving/retired government officers/employees (with some lower-level exceptions); pensioners with monthly pension Rs 10,000+ (with exceptions); income taxpayers in the last assessment year; registered practicing professionals (doctors, engineers, lawyers, chartered accountants, architects).
**Model:** That is not covered by what was retrieved. The excerpts do not name any categories of people excluded from PM-KISAN.
**Correctness:** incorrect — The model incorrectly claims the retrieved excerpts do not name any excluded categories, whereas the reference answer clearly lists them.
**Faithful:** True — The model correctly states that the provided excerpts do not name any categories of people excluded from PM-KISAN.

### pmjay-1 (ayushman_bharat_pmjay)
**Q:** When and where was AB-PMJAY launched?
**Retrieved from:** ['ujjwala_yojana', 'jan_dhan_yojana', 'ayushman_bharat_pmjay', 'ayushman_bharat_pmjay']
**Gold:** It was launched on 23rd September 2018, in the state of Goa, with a simultaneous national launch in Ranchi, Jharkhand.
**Model:** That is not covered by what was retrieved.
**Correctness:** incorrect — The model's answer completely fails to provide the specific launch date and locations mentioned in the reference answer.
**Faithful:** True — The model's answer states that the launch date and location are not covered by the retrieved source, which is a correct and faithful assessment since the provided document excerpts do not contain this information.

### pmjay-4 (ayushman_bharat_pmjay)
**Q:** What database is used to identify AB-PMJAY beneficiaries?
**Retrieved from:** ['ayushman_bharat_pmjay', 'ayushman_bharat_pmjay', 'ayushman_bharat_pmjay', 'ayushman_bharat_pmjay']
**Gold:** The Socio-Economic Caste Census (SECC) 2011 database, along with estimated existing RSBY beneficiary families not in the SECC database.
**Model:** AB-PMJAY identifies beneficiaries based on the deprivation criteria in the Socio-Economic Caste Census (SECC) 2011 database. Patients having a PM-JAY Ayushman card or a Ration card as per SECC data are eligible. Senior citizens aged 70 years and above who are already availing benefits of other public health insurance schemes may choose either their existing scheme or opt for AB-PMJAY. Those under private health insurance or ESI schemes are separately eligible to avail AB-PMJAY benefits.
**Correctness:** partial — The model correctly identifies the SECC 2011 database as the basis for AB-PMJAY beneficiary identification but omits the critical detail about estimated existing RSBY beneficiary families who are not in the SECC database.
**Faithful:** True — Every claim in the model's answer is directly supported by the source document.

### pmay-4 (pmay_housing)
**Q:** Is woman ownership or co-ownership mandatory for PMAY beneficiaries, and does it apply to all income categories?
**Retrieved from:** ['pmay_housing', 'pmay_housing', 'pmay_housing', 'ujjwala_yojana']
**Gold:** Woman ownership/co-ownership is required for the EWS category (though not mandatory in cases of construction or extension). It does not apply to LIG, MIG I, or MIG II categories.
**Model:** PM-KISAN provides: For the EWS category, ownership or co-ownership by a woman member of the family is required (though not mandatory in cases of construction or extension). This requirement does not apply to the LIG, MIG I, or MIG II categories.

That is not covered by what was retrieved.
**Correctness:** correct — The model's answer accurately states that woman ownership/co-ownership is required for the EWS category (with the noted exception for construction/extension) and does not apply to LIG, MIG I, or MIG II categories.
**Faithful:** False — The model's answer incorrectly attributes the PMAY women ownership requirement to PM-KISAN instead of PMAY.

### jandhan-1 (jan_dhan_yojana)
**Q:** When was PMJDY launched, and what is its main objective?
**Retrieved from:** ['jan_dhan_yojana', 'ujjwala_yojana', 'jan_dhan_yojana', 'jan_dhan_yojana']
**Gold:** Launched on 28th August 2014. It is India's National Mission for Financial Inclusion, aiming to give every unbanked household access to a savings account, credit, insurance, and pension at affordable cost.
**Model:** PMJDY is India's National Mission for Financial Inclusion, launched on 28th August 2014. It is implemented by the Department of Financial Services, Ministry of Finance, in coordination with public and private sector banks, regional rural banks, and cooperative banks. PMJDY is one of the largest financial inclusion programmes in the world, with over 50 crore accounts opened since inception, cumulatively holding more than Rs 2 lakh crore in deposits.
**Correctness:** correct — The model correctly states the launch date of 28th August 2014 and accurately describes it as India's National Mission for Financial Inclusion with the same core objective as the reference.
**Faithful:** False — The model's answer does not state the main objective of PMJDY, which is required by the question.

### ujjwala-2 (ujjwala_yojana)
**Q:** What is provided free of cost under PMUY?
**Retrieved from:** ['ujjwala_yojana', 'ayushman_bharat_pmjay', 'ayushman_bharat_pmjay', 'pmay_housing']
**Gold:** The LPG connection itself (security deposit for the cylinder and pressure regulator), a free first refill, and — under Ujjwala 2.0 — a free stove.
**Model:** PMUY provides over 10 crore LPG connections free of cost, making it one of the largest clean-cooking-fuel access programmes globally.
**Correctness:** incorrect — The model's answer discusses the scale of the program rather than the specific items provided free of cost under PMUY, which is the substance of the reference answer.
**Faithful:** True — The source document explicitly states that over 10 crore LPG connections have been released under PMUY, which aligns with the model's claim that PMUY provides over 10 crore LPG connections.
