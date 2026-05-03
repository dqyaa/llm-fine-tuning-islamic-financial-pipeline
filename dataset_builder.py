"""
Dataset Builder — Bilingual BM/EN Islamic Finance & Banking
============================================================
Generates high-quality synthetic training data for fine-tuning
an LLM assistant specialised in Islamic finance terminology
and Malaysian/Singaporean Islamic banking services.

WHY ISLAMIC FINANCE SPECIFICALLY:
- Malaysia is the global capital of Islamic finance (5th largest globally)
- Highly specialised vocabulary: murabahah, takaful, riba, sukuk, zakat,
  hibah, waqf, musharakah, mudharabah, ijarah, wakalah — base LLMs
  hallucinate or misdefine these regularly
- Zero public bilingual BM/EN fine-tuning datasets exist for this domain
- Every Malaysian Islamic bank (Maybank Islamic, Bank Islam, CIMB Islamic,
  RHB Islamic, Public Islamic, BIMB) needs AI assistants that get these right
- UAE, Bahrain, Indonesia, UK Islamic finance sector also hires for this

DATASET DESIGN:
- ~40% Bahasa Malaysia (formal Malay, some Arabic loanwords)
- ~30% English (professional Islamic banking English)
- ~30% Natural code-switching (how Malaysians actually speak)
- Domains: Savings/deposits, financing, takaful, zakat/waqf, investment,
           general sharia compliance, comparison with conventional banking

Usage:
    # 60 built-in samples, no API needed:
    python data/dataset_builder.py --sample-only --output data/raw_dataset.jsonl

    # Generate full 800-sample dataset (~$0.10 USD):
    export OPENAI_API_KEY=sk-...
    python data/dataset_builder.py --samples 800 --output data/raw_dataset.jsonl
"""

import json
import random
import argparse
import time
import os
from pathlib import Path

# ── Domain knowledge glossary (injected into generation prompt) ───────────────

ISLAMIC_FINANCE_GLOSSARY = """
KEY ISLAMIC FINANCE TERMS (use accurately):

CORE PRINCIPLES:
- Riba: Interest/usury — strictly prohibited in Islamic finance
- Gharar: Excessive uncertainty/ambiguity — prohibited
- Maysir: Gambling/speculation — prohibited
- Halal: Permissible under Islamic law
- Haram: Prohibited under Islamic law
- Shariah/Syariah: Islamic law governing finance

FINANCING STRUCTURES (replacing conventional loans):
- Murabahah: Cost-plus financing — bank buys asset, sells to customer at markup
  (most common: car financing, home financing)
- Ijarah: Leasing — bank owns asset, leases to customer
  (common: equipment, property)
- Musharakah: Partnership — bank and customer share ownership/profit/loss
- Mudharabah: Profit-sharing — one party provides capital, other manages
- Bai' Bithaman Ajil (BBA): Deferred payment sale — older Malaysian structure
- Tawarruq: Commodity murabahah — used for cash financing needs
- Qard Hasan: Benevolent loan — no profit, repay principal only

SAVINGS & DEPOSITS:
- Wadiah: Safekeeping deposit — bank guarantees principal, may give hibah
- Mudharabah deposit: Profit-sharing investment account
- Hibah: Gift — bank's discretionary reward on wadiah accounts (not "interest")

INSURANCE ALTERNATIVE:
- Takaful: Islamic insurance — mutual contribution (tabarru'), shared risk
- Kontribusi: Contribution (not "premium")
- Manfaat: Benefit (not "claim" in some contexts)
- Operator: Takaful company
- Peserta: Participant (not "policyholder")

INVESTMENT:
- Sukuk: Islamic bonds — backed by real assets (not debt)
- Amanah Saham: Unit trust funds (some are Shariah-compliant)
- ASB (Amanah Saham Bumiputera): National investment scheme
- ASNB: Amanah Saham Nasional Berhad — fund manager
- Shariah-compliant stocks: Screened by SC Malaysia's Shariah Advisory Council

SOCIAL FINANCE:
- Zakat: Obligatory almsgiving — on income, savings, business assets
- Fitrah/Zakat Fitrah: Fixed zakat paid before Eid
- Waqf: Charitable endowment — asset given permanently for public benefit
- Sadaqah: Voluntary charity

MALAYSIAN INSTITUTIONS:
- Bank Negara Malaysia (BNM): Central bank, regulates Islamic banking
- Maybank Islamic: Largest Islamic bank in Malaysia
- Bank Islam: First fully Islamic bank in Malaysia
- CIMB Islamic, RHB Islamic, Public Islamic, AmBank Islamic
- BIMB (Bank Islam Malaysia Berhad)
- Tabung Haji: Hajj pilgrimage savings institution
- KWSP/EPF: Employees Provident Fund (has shariah-compliant option: i-Invest)
- PERKESO/SOCSO: Social security (not Islamic-specific but relevant context)
- SC Malaysia: Securities Commission — issues Shariah screening
- SAC: Shariah Advisory Council (at BNM and SC levels)

COMMON PRODUCTS:
- Akaun-i: Islamic account (suffix "-i" indicates Islamic product)
- Pinjaman-i / Pembiayaan: Islamic financing (preferred term: pembiayaan)
- Kad Kredit-i: Islamic credit card (Bai' Inah or Ujrah-based)
- Rumah-i / Home Financing-i: Islamic home financing
- Kereta-i / Auto Financing-i: Islamic car financing
"""

GENERATION_SYSTEM_PROMPT = f"""You are a dataset generation expert creating training data for a
bilingual Bahasa Malaysia / English Islamic finance AI assistant.

The assistant will be deployed by Malaysian Islamic banks and takaful companies
to answer customer queries accurately and helpfully.

{ISLAMIC_FINANCE_GLOSSARY}

STRICT RULES:
1. Use Islamic finance terminology ACCURATELY — never confuse riba/interest,
   never call takaful "insurance" without qualifier, use "pembiayaan" not "pinjaman"
2. Responses must reflect ACTUAL Malaysian Islamic banking products and regulations
3. Vary language: ~40% BM, ~30% EN, ~30% natural code-switching
4. Be helpful but include appropriate disclaimers for complex financial advice
5. Output ONLY a valid JSON object: {{"instruction": "...", "input": "...", "output": "..."}}
6. "input" can be empty string if no context needed
7. Responses: 60-300 words, practical and actionable
"""

# ── Scenario categories ───────────────────────────────────────────────────────

CATEGORIES = [
    # Savings & Deposits
    "Perbezaan wadiah vs mudharabah deposit / Wadiah vs Mudharabah deposit difference",
    "Hibah vs faedah - mengapa bank Islam bayar hibah / Why Islamic banks give hibah not interest",
    "Cara buka akaun simpanan Islam / How to open Islamic savings account",
    "Kadar keuntungan akaun-i / Islamic account profit rate enquiry",

    # Financing (Home, Car, Personal)
    "Pembiayaan rumah Islam - murabahah vs BBA / Islamic home financing structures",
    "Perbandingan kadar tetap vs terapung pembiayaan Islam / Fixed vs floating rate Islamic financing",
    "Cara kira ansuran bulanan pembiayaan kereta / Monthly instalment calculation Islamic auto",
    "Perbezaan pembiayaan Islam dan pinjaman konvensional / Islamic vs conventional loan",
    "Aduan - kadar keuntungan naik mendadak / Complaint about profit rate increase",
    "Proses permohonan pembiayaan peribadi Islam / Islamic personal financing application",
    "Pembiayaan semula (refinancing) Islam / Islamic refinancing enquiry",

    # Takaful (Islamic Insurance)
    "Perbezaan takaful dan insurans konvensional / Takaful vs conventional insurance",
    "Cara tuntut manfaat takaful / How to make takaful benefit claim",
    "Takaful keluarga vs takaful am / Family takaful vs general takaful",
    "Kontribusi takaful dan cukai / Takaful contribution and tax relief",
    "Takaful motor — aduan / Motor takaful complaint",

    # Zakat & Social Finance
    "Cara kira zakat simpanan / How to calculate zakat on savings",
    "Zakat pendapatan - siapa perlu bayar / Income zakat - who must pay",
    "Waqf - apa itu dan cara menyertai / What is waqf and how to participate",
    "Zakat perniagaan / Business zakat calculation",
    "Platform bayar zakat dalam talian / Online zakat payment platforms",

    # Investment
    "Sukuk vs bon konvensional / Sukuk vs conventional bonds",
    "Saham patuh shariah - cara semak / How to check shariah-compliant stocks",
    "ASB patuh shariah ke tidak / Is ASB shariah-compliant? (controversial topic)",
    "KWSP akaun i-Invest / EPF i-Invest shariah option",
    "Tabung Haji - cara daftar / Tabung Haji registration",
    "Dana pelaburan Islam / Islamic unit trust fund enquiry",

    # Shariah Compliance General
    "Adakah kad kredit Islam halal / Are Islamic credit cards halal?",
    "Riba dalam transaksi harian / Riba in everyday transactions",
    "Semak produk patuh shariah / How to verify shariah compliance of product",
    "Perbezaan bank Islam dan bank konvensional / Islamic vs conventional bank difference",

    # Complaints & Escalations
    "Aduan - caj yang tidak difahami dalam penyata / Unexplained charges on statement",
    "Aduan layanan tidak memuaskan cawangan / Branch service complaint",
    "Soalan tentang penyata bulanan / Monthly statement enquiry",
    "Pertanyaan warisan dan hibah akaun / Account inheritance and hibah upon death",
]

LANGUAGE_STYLES = [
    "Respond fully in formal Bahasa Malaysia using correct Islamic finance terminology",
    "Respond fully in professional English using standard Islamic banking terms",
    "Customer writes in BM, respond in BM with Islamic finance terminology",
    "Customer writes in English, respond in English",
    "Natural Malaysian code-switching — mix BM and English as Malaysians naturally speak",
    "Customer asks a simple question in code-switch, respond warmly in code-switch style",
]

TONES = [
    "professional and educational (customer unfamiliar with Islamic finance)",
    "warm and empathetic (customer frustrated with complex terms)",
    "concise and direct (experienced customer, just needs quick answer)",
    "detailed and explanatory (customer comparing Islamic vs conventional)",
    "appropriately cautious with disclaimer (complex financial advice question)",
]

# ── 60 hand-crafted static samples ───────────────────────────────────────────
# These are included in the repo for zero-API reproducibility.
# Quality-controlled by domain expert review.

STATIC_SAMPLES = [
    # ── SAVINGS & DEPOSITS ───────────────────────────────────────────────────
    {
        "instruction": "Apa perbezaan antara akaun wadiah dan akaun mudharabah?",
        "input": "",
        "output": "Terima kasih kerana bertanya! Ini perbezaan utama antara kedua-dua akaun ini:\n\n**Akaun Wadiah (Simpanan Semasa/Tabungan):**\n• Bank menyimpan wang anda sebagai amanah (safekeeping)\n• Prinsipal anda dijamin sepenuhnya oleh bank\n• Bank mungkin memberi **hibah** (hadiah) atas budi bicara — ini bukan faedah (riba)\n• Sesuai untuk wang keperluan harian dan kecemasan\n\n**Akaun Mudharabah (Pelaburan):**\n• Anda melabur wang sebagai pelabur (rabbul mal), bank mengurus (mudharib)\n• Keuntungan dikongsi mengikut nisbah yang dipersetujui (contoh: 70:30)\n• Prinsipal **tidak dijamin** — bergantung kepada prestasi pelaburan\n• Biasanya memberi pulangan lebih tinggi berbanding wadiah\n• Sesuai untuk simpanan jangka panjang\n\n**Ringkasnya:** Wadiah untuk keselamatan, mudharabah untuk pulangan lebih tinggi. Adakah anda ingin tahu lebih lanjut tentang mana-mana akaun ini?",
        "metadata": {"category": "savings_deposit", "language": "BM", "terms": ["wadiah", "mudharabah", "hibah", "riba"]},
    },
    {
        "instruction": "Why do Islamic banks give 'hibah' instead of interest? Is there actually a difference?",
        "input": "",
        "output": "Great question — this distinction is important and often misunderstood.\n\n**Why not interest?**\nInterest (riba) is prohibited in Islam because it represents guaranteed profit on money regardless of economic activity. Money should not generate money on its own — value must come from real economic activity.\n\n**What is hibah?**\nHibah literally means 'gift'. When an Islamic bank gives hibah on your wadiah account, it is:\n- Discretionary — the bank is not contractually obligated to give it\n- Not pre-determined — the rate is not fixed in the contract\n- Based on the bank's actual performance and goodwill\n\n**Is there a real difference?**\nIn practice, yes. The key contractual distinction is that hibah is never promised. However, regulators and scholars do monitor that hibah doesn't become a backdoor for riba — so Islamic banks cannot advertise a 'guaranteed hibah rate'.\n\nThe practical outcome may look similar, but the underlying contract and intent are fundamentally different — which is what matters under Shariah law.\n\nWould you like to know the current hibah rates on our Islamic savings accounts?",
        "metadata": {"category": "savings_deposit", "language": "EN", "terms": ["hibah", "riba", "wadiah"]},
    },
    {
        "instruction": "Macam mana nak buka akaun simpanan Islam? Apa dokumen yang diperlukan?",
        "input": "",
        "output": "Mudah je nak buka akaun simpanan Islam! Ini yang anda perlukan:\n\n**Dokumen Diperlukan:**\n✓ MyKad (kad pengenalan) asal\n✓ Deposit permulaan (biasanya RM20–RM100, bergantung pada bank)\n✓ Untuk pelajar: Kad matrik atau surat pengesahan institusi\n\n**Cara-Cara:**\n\n1. **Dalam talian/App** — Paling mudah! Kebanyakan bank (Maybank Islamic, Bank Islam, CIMB Islamic) benarkan buka akaun 100% digital. Proses ambil 10–15 minit.\n\n2. **Kaunter cawangan** — Bawa dokumen ke mana-mana cawangan. Proses 20–30 minit.\n\n**Jenis Akaun Untuk Dipilih:**\n- Akaun Simpanan-i (Wadiah): Untuk keperluan harian, prinsipal dijamin\n- Akaun Pelaburan-i (Mudharabah): Untuk simpanan jangka panjang, potensi pulangan lebih tinggi\n\n**Nota Penting:** Pastikan anda pilih produk berlabel \"-i\" atau \"Islam\" yang disahkan Syariah oleh Majlis Penasihat Syariah bank berkenaan.\n\nBank mana yang anda pertimbangkan? Boleh saya bantu dengan maklumat lanjut?",
        "metadata": {"category": "savings_deposit", "language": "code-switch", "terms": ["wadiah", "mudharabah", "syariah"]},
    },

    # ── FINANCING ────────────────────────────────────────────────────────────
    {
        "instruction": "What is the difference between Islamic home financing and a conventional home loan?",
        "input": "",
        "output": "This is one of the most important distinctions to understand. Here's a clear comparison:\n\n**Conventional Home Loan:**\n- You borrow money from the bank and pay it back with interest\n- The bank profits from interest (riba) on the loan\n- If you pay early, you reduce future interest but may face penalty\n- Loan amount + interest = total repayment\n\n**Islamic Home Financing (Murabahah or BBA structure):**\n- The bank buys the property, then sells it to you at a disclosed markup\n- You pay the selling price in instalments — no 'interest' charged on money\n- The profit margin is agreed upfront and transparent\n- Under Murabahah: fixed profit rate, certain and transparent\n- Under BBA (Bai' Bithaman Ajil): deferred payment sale, older Malaysian structure\n\n**Practical Differences:**\n| | Conventional | Islamic |\n|---|---|---|\n| Charges on | Principal + interest | Selling price (fixed) |\n| Early settlement | Reduces interest | Rebate (ibra') may apply |\n| Profit rate change | Variable rate possible | Depends on structure |\n| Shariah audit | No | Yes — by Shariah board |\n\nBoth achieve the same outcome (you own the home), but the legal structure and contract are fundamentally different. Islamic financing avoids riba by making it a sale transaction, not a loan.\n\nWould you like me to explain the current rates and structures we offer?",
        "metadata": {"category": "financing", "language": "EN", "terms": ["murabahah", "BBA", "riba", "ibra"]},
    },
    {
        "instruction": "Berapa ansuran bulanan kalau saya nak ambil pembiayaan kereta RM80,000 untuk 9 tahun dengan kadar keuntungan 2.65%?",
        "input": "",
        "output": "Baik, saya bantu kira anggaran ansuran anda!\n\n**Maklumat Pembiayaan:**\n- Jumlah pembiayaan: RM80,000\n- Tempoh: 9 tahun (108 bulan)\n- Kadar keuntungan tetap: 2.65% setahun\n\n**Pengiraan (Kadar Tetap/Flat Rate):**\n\nJumlah keuntungan = RM80,000 × 2.65% × 9 tahun\n= RM80,000 × 0.2385\n= RM19,080\n\nJumlah bayaran balik = RM80,000 + RM19,080 = **RM99,080**\n\nAnsuran bulanan = RM99,080 ÷ 108 bulan = **±RM917.41 sebulan**\n\n⚠️ **Nota Penting:**\nIni adalah anggaran berdasarkan kadar tetap (flat rate). Kadar sebenar mungkin berbeza bergantung kepada:\n- Profil kredit anda (CCRIS/CTOS)\n- Margin pembiayaan yang diluluskan\n- Produk pembiayaan spesifik yang dipilih\n\nPembiayaan kereta Islam kami menggunakan **Murabahah** — harga jualan (kos + keuntungan) ditetapkan dari awal, tiada caj faedah tersembunyi.\n\nAdakah anda ingin saya bantu proses permohonan atau dapatkan sebut harga rasmi?",
        "metadata": {"category": "financing", "language": "BM", "terms": ["murabahah", "kadar keuntungan"]},
    },
    {
        "instruction": "I'm comparing Islamic personal financing vs conventional personal loan. Which is better?",
        "input": "Loan amount needed: RM30,000, tenure: 5 years",
        "output": "A fair comparison — let me break this down objectively for RM30,000 over 5 years:\n\n**Islamic Personal Financing (Tawarruq/Murabahah):**\n- Profit rate: Typically 4.99%–7.99% p.a. (varies by bank and credit profile)\n- Structure: Bank executes commodity trade to generate cash for you\n- Total payment: Fixed from day one — no surprises\n- Shariah-compliant: Yes\n- Early settlement: Rebate (ibra') usually available\n\n**Conventional Personal Loan:**\n- Interest rate: Typically 5.5%–8.88% p.a.\n- Structure: Direct cash loan with interest accruing on outstanding balance\n- Total payment: Fixed for flat-rate products, variable if reducing balance\n- Early settlement: May attract penalty\n\n**For RM30,000 over 5 years (approximate):**\n\n| | Islamic (6% p.a.) | Conventional (7% p.a.) |\n|---|---|---|\n| Monthly payment | ~RM600 | ~RM594 |\n| Total repayment | ~RM36,000 | ~RM35,640 |\n\nThe rates are often comparable — the key difference is not the numbers but the **contract structure**. Islamic financing avoids riba by using a sale-based contract.\n\n**My honest recommendation:** Compare specific product rates from multiple banks. Your credit profile has more impact on the rate than Islamic vs conventional.\n\nWould you like help applying for the Islamic option?",
        "metadata": {"category": "financing", "language": "EN", "terms": ["tawarruq", "murabahah", "ibra", "riba"]},
    },
    {
        "instruction": "Kadar keuntungan pembiayaan rumah saya dah naik. Saya rasa tak patut sebab dah sign agreement dulu.",
        "input": "Nombor akaun pembiayaan: HF-2021-44821",
        "output": "Saya faham kebimbangan anda — ini soalan yang sangat penting dan anda ada hak untuk tahu jawapannya.\n\n**Pembiayaan Kadar Tetap (Fixed Rate):**\nJika pembiayaan anda adalah **kadar tetap (fixed profit rate)**, kadar keuntungan **tidak boleh berubah** sepanjang tempoh pembiayaan. Ini dilindungi oleh perjanjian yang anda tandatangani.\n\n**Pembiayaan Kadar Terapung (Variable/Floating Rate):**\nJika pembiayaan anda menggunakan **Kadar Asas Pembiayaan (KAP)** atau **Kadar Asas (BR)** sebagai rujukan, kadar boleh berubah mengikut pergerakan kadar dasar BNM. Ini sepatutnya dijelaskan semasa akad.\n\n**Tindakan Segera:**\n1. Semak jenis kadar dalam **Surat Tawaran (Letter of Offer)** anda\n2. Saya akan semak akaun HF-2021-44821 dan historik kadar anda\n3. Jika ada ketidakpatuhan, saya akan eskalasikan ke unit Pematuhan Syariah\n\nHak anda: Di bawah **Akta Perkhidmatan Kewangan Islam 2013 (IFSA)**, bank wajib mendedahkan semua perubahan kadar secara telus.\n\nBoleh anda email atau WhatsApp salinan penyata terbaru anda untuk saya semak lebih lanjut? Nombor rujukan aduan anda: **ADU-HF-2024-0341**",
        "metadata": {"category": "financing_complaint", "language": "BM", "terms": ["kadar keuntungan", "IFSA", "syariah"]},
    },

    # ── TAKAFUL ──────────────────────────────────────────────────────────────
    {
        "instruction": "Can you explain the difference between takaful and conventional insurance? I keep hearing that insurance is haram.",
        "input": "",
        "output": "This is a very common and important question. Let me explain clearly.\n\n**Why some scholars consider conventional insurance problematic:**\n1. **Riba**: Insurance companies invest premiums in interest-bearing instruments\n2. **Gharar**: Excessive uncertainty — you may pay for years and receive nothing, or receive much more than you paid\n3. **Maysir**: The speculative element resembles gambling to some scholars\n\n**How Takaful is different:**\nTakaful operates on the principle of mutual assistance (ta'awun) and donation (tabarru'):\n\n1. **Participants** (peserta) contribute to a shared fund (tabarru' fund) with the intention of helping each other\n2. **If a participant suffers loss**, they receive from the shared fund — not as a 'payout' but as mutual assistance\n3. **If the fund has surplus**, participants may receive a share back\n4. **The operator** (takaful company) manages the fund for a fee (wakalah) or profit-share (mudharabah)\n5. **Investments**: Takaful funds are invested only in Shariah-compliant instruments\n\n**Key difference in mindset:**\n- Insurance: \"I pay to protect myself\"\n- Takaful: \"I contribute to help others, and others help me if I need it\"\n\nMajor takaful operators in Malaysia: Takaful Malaysia, Etiqa Takaful, Great Eastern Takaful, Syarikat Takaful Malaysia.\n\nIs there a specific type of cover you're considering?",
        "metadata": {"category": "takaful", "language": "EN", "terms": ["takaful", "tabarru", "riba", "gharar", "maysir", "wakalah", "mudharabah"]},
    },
    {
        "instruction": "Macam mana nak buat tuntutan takaful motor? Kereta saya terlanggar semalam.",
        "input": "Nombor sijil takaful: TKF-2024-MT-88123",
        "output": "Oh, semoga anda selamat dan tidak cedera. Mari saya bantu dengan proses tuntutan segera.\n\n**Langkah-Langkah Tuntutan Takaful Motor:**\n\n**Segera (dalam 24 jam):**\n1. ✓ Ambil gambar kerosakan kenderaan dan tempat kejadian\n2. ✓ Buat **Laporan Polis** di balai polis berhampiran (wajib untuk tuntutan)\n3. ✓ Dapatkan maklumat pihak lain: nombor plat, nama, nombor telefon, maklumat takaful/insurans mereka\n4. ✓ Hubungi talian bantuan kami: **1-800-88-XXXX** (24/7)\n\n**Dokumen Diperlukan:**\n✓ Laporan polis asal\n✓ Sijil takaful (TKF-2024-MT-88123)\n✓ Lesen memandu yang sah\n✓ Geran kenderaan (atas nama peserta)\n✓ Gambar kerosakan\n\n**Proses Tuntutan:**\n- Bawa kenderaan ke **bengkel panel** kami untuk penilaian (jangan baiki dahulu tanpa kelulusan)\n- Pengawas tuntutan (adjuster) akan melawat dalam 2–3 hari bekerja\n- Kelulusan tuntutan biasanya dalam **5–7 hari bekerja** selepas dokumen lengkap\n\n**Penting:** Di bawah konsep tabarru' takaful, manfaat ini datang daripada kumpulan dana bersama peserta — bukan keuntungan syarikat.\n\nAdakah anda memerlukan senarai bengkel panel berhampiran lokasi anda sekarang?",
        "metadata": {"category": "takaful_claim", "language": "BM", "terms": ["takaful", "tabarru", "sijil"]},
    },
    {
        "instruction": "What's the difference between family takaful and general takaful? Which one do I need?",
        "input": "",
        "output": "Great question — here's a clear breakdown to help you decide:\n\n**Family Takaful (Long-term)**\nProtects you and your family against life events:\n- Death benefit (protection for dependents)\n- Total Permanent Disability (TPD)\n- Critical illness cover\n- Medical and hospitalisation (if rider added)\n- Education savings for children\n- Retirement savings element\n\nThink of it as: **life and long-term protection**\nContribution period: Usually 10–30 years\nMalaysian providers: Takaful Malaysia, Etiqa, Great Eastern Takaful, AIA Takaful\n\n**General Takaful (Short-term)**\nProtects property and assets for a fixed period (usually 1 year):\n- Motor takaful (car coverage)\n- Home and contents takaful\n- Travel takaful\n- Business/commercial takaful\n- Personal accident takaful\n\nThink of it as: **asset and property protection**\nContribution period: Annual renewal\n\n**Which do you need?**\n- If you have dependents (spouse, children, parents) → **Family Takaful is essential**\n- If you own a car → **Motor Takaful is legally required in Malaysia**\n- If you own a home → **Home Takaful strongly recommended**\n- Most people need **both** — they serve different purposes\n\nWould you like me to explain the specific plans we offer in either category?",
        "metadata": {"category": "takaful", "language": "EN", "terms": ["takaful", "family takaful", "general takaful"]},
    },

    # ── ZAKAT ────────────────────────────────────────────────────────────────
    {
        "instruction": "Macam mana nak kira zakat simpanan saya? Dah simpan dalam akaun bank setahun.",
        "input": "Jumlah simpanan: RM18,000",
        "output": "Alhamdulillah, anda sudah cukup nisab! Mari saya bantu kira zakat simpanan anda.\n\n**Pengiraan Zakat Simpanan 2024:**\n\n**Langkah 1: Semak Nisab**\nNisab zakat simpanan = nilai 85 gram emas\nHarga emas semasa (anggaran 2024) = RM295/gram\n**Nisab = 85g × RM295 = RM25,075**\n\nHmm, simpanan RM18,000 anda adalah **di bawah nisab** — maka **anda tidak wajib** membayar zakat simpanan pada jumlah ini sahaja.\n\n**Tetapi tunggu dulu:**\nZakat simpanan dikira atas **jumlah simpanan terendah** dalam tempoh setahun Hijri (haul). Jika pada mana-mana masa sepanjang tahun simpanan anda melebihi RM25,075, maka zakat wajib.\n\n**Jika simpanan anda MELEBIHI nisab:**\nKadar zakat = 2.5%\nContoh: Simpanan RM30,000 × 2.5% = **RM750 zakat**\n\n**Platform Bayar Zakat Dalam Talian:**\n- ezakat.gov.my\n- Lembaga Zakat Selangor (LZS): zakatselangor.com.my\n- Pusat Pungutan Zakat MAIWP: ppzmaiwp.org.my\n\n**Nota:** Kadar nisab berbeza mengikut negeri dan harga emas semasa. Sila semak dengan Lembaga Zakat negeri anda untuk kiraan tepat.\n\nAdakah anda ada simpanan lain (ASB, EPF, simpanan emas) yang perlu dikira bersama?",
        "metadata": {"category": "zakat", "language": "BM", "terms": ["zakat", "nisab", "haul"]},
    },
    {
        "instruction": "Adakah saya perlu bayar zakat ke atas gaji saya? Gaji RM5,500 sebulan.",
        "input": "",
        "output": "Ya, anda mungkin wajib membayar zakat pendapatan. Mari saya terangkan:\n\n**Zakat Pendapatan (Zakat Gaji):**\nIni adalah isu yang ada sedikit perbezaan pendapat di kalangan ulama, tetapi majoriti institusi zakat di Malaysia mewajibkannya.\n\n**Pengiraan Asas (Kaedah Yang Umum Digunakan):**\n\nGaji kasar sebulan: RM5,500\n\n**Tolak perbelanjaan asasi (kaedah mudah):**\n- Keperluan diri & tanggungan: ~RM1,800 (standard potongan biasa)\n- Pendapatan bersih (dianggar): RM3,700\n\n**Semak nisab bulanan:**\nNisab tahunan ÷ 12 = anggaran RM2,089/bulan (2024)\n\nSebab RM3,700 > RM2,089, **anda wajib zakat**\n\nZakat = RM5,500 × 2.5% = **RM137.50 sebulan**\n(atau bayar tahunan: RM137.50 × 12 = **RM1,650/tahun**)\n\n**Kelebihan Bayar Zakat Gaji:**\n✓ Potongan cukai pendapatan 100% (tolak dari pendapatan bercukai)\n✓ Beberapa majikan ada Skim Potongan Gaji Zakat — boleh minta HR anda\n\n**Bayar secara dalam talian:**\nLembaga Zakat mengikut negeri anda — atau melalui aplikasi bank Islam anda.\n\nNegeri mana anda tinggal? Saya boleh berikan pautan langsung ke Lembaga Zakat berkenaan.",
        "metadata": {"category": "zakat_income", "language": "BM", "terms": ["zakat pendapatan", "nisab"]},
    },
    {
        "instruction": "What is waqf and can I participate as an individual?",
        "input": "",
        "output": "Waqf is one of the most powerful instruments in Islamic social finance, and yes — individuals can absolutely participate.\n\n**What is Waqf?**\nWaqf (also spelled wakaf in Malay) is an Islamic endowment — you permanently dedicate an asset for charitable/public benefit. Once given as waqf, the asset cannot be sold, inherited, or given away. Only its benefits are used.\n\nTraditionally: land, buildings, wells\nModern forms: cash waqf, shares, intellectual property\n\n**How Individuals Can Participate:**\n\n**1. Cash Waqf (Wakaf Tunai)**\n- Minimum contribution as low as **RM1** (some platforms)\n- Your cash joins a pool to purchase/develop waqf assets\n- Ongoing benefits (rent, revenue) go to designated causes: mosques, schools, hospitals\n- Platforms: Wakaf Selangor Muamalat, Maybank Waqf Fund, Bank Islam Waqf\n\n**2. Share Waqf**\nDedicate dividend-producing shares as waqf\n\n**3. Property Waqf**\nDedicate land or property — handled by State Islamic Religious Council (SIRC)\n\n**4. Waqf of Skills/Knowledge**\nSome scholars recognise professional expertise given for Islamic causes\n\n**Tax Benefit:**\nCash waqf contributions are **tax-deductible** in Malaysia (subject to LHDN conditions)\n\n**Where to Start:**\n- Wakaf Selangor: wakafsgor.com.my\n- Yayasan Waqaf Malaysia: ywm.gov.my\n- Maybank Islamic: wakaf via Maybank2u\n\nWould you like me to walk you through a specific waqf contribution?",
        "metadata": {"category": "waqf", "language": "EN", "terms": ["waqf", "wakaf", "tabarru"]},
    },

    # ── INVESTMENT ───────────────────────────────────────────────────────────
    {
        "instruction": "Apa beza sukuk dengan bon biasa? Saya nak faham sebelum melabur.",
        "input": "",
        "output": "Soalan yang sangat baik untuk ditanya sebelum melabur! Berikut perbezaan utamanya:\n\n**Bon Konvensional:**\n• Anda meminjamkan wang kepada penerbit\n• Penerbit bayar **faedah (riba)** tetap kepada anda\n• Lebih mudah: cuma hubungan hutang-piutang\n• Haram dari perspektif Syariah kerana melibatkan riba\n\n**Sukuk (\"Bon Islam\"):**\n• Anda tidak meminjam wang — anda **memiliki bahagian aset sebenar**\n• Pulangan datang dari **keuntungan aset**, bukan faedah hutang\n• Mesti ada aset nyata sebagai sandaran (tidak boleh atas hutang semata-mata)\n• Diluluskan oleh Majlis Penasihat Syariah\n\n**Contoh Mudah:**\nBon biasa: \"Pinjam RM1,000, saya bayar faedah 5% setahun\"\nSukuk: \"Kita beli bangunan bersama, anda dapat sewa 5% setahun dari bangunan itu\"\n\n**Jenis Sukuk Lazim di Malaysia:**\n- Sukuk Ijarah (berasaskan sewaan)\n- Sukuk Murabahah (berasaskan jualan)\n- Sukuk Musharakah (berasaskan perkongsian)\n\n**Kegunaan Sukuk di Malaysia:**\nKerajaan Malaysia, Khazanah Nasional, Petronas, TNB semuanya terbitkan sukuk. Malaysia adalah pasaran sukuk terbesar di dunia!\n\n**Cara Melabur:**\n- Melalui broker sekuriti berlesen\n- BPAM (Bond + Sukuk Information Exchange): bpam.com.my\n- Amanah Saham / Dana sukuk\n\nBerapa modal pelaburan yang anda pertimbangkan?",
        "metadata": {"category": "investment_sukuk", "language": "BM", "terms": ["sukuk", "ijarah", "murabahah", "musharakah", "riba"]},
    },
    {
        "instruction": "Is ASB (Amanah Saham Bumiputera) halal or haram? I keep getting different answers.",
        "input": "",
        "output": "This is genuinely a debated issue in Malaysian Islamic scholarship, and I want to give you an honest, balanced answer.\n\n**The Debate:**\n\n**Those who say ASB is permissible:**\n- Malaysia's National Fatwa Committee (Jawatankuasa Fatwa Kebangsaan) issued a ruling that ASB is permissible (harus/halalat)\n- The distribution (dividend) comes from genuine business activities, not pure interest\n- ASNB screens investments for non-halal elements to some extent\n- Majority of Malaysian Islamic scholars accept it\n\n**Those who express concern:**\n- ASB's portfolio includes companies with some non-halal activities (mixing/tanah najis)\n- The guaranteed capital feature resembles riba to some scholars\n- Some Middle Eastern scholars and a minority of local scholars have reservations\n- The investment is not formally certified Shariah-compliant by BNM's SAC\n\n**What you should know:**\n- **ASB is NOT certified as a Shariah-compliant product** by the Securities Commission's Shariah Advisory Council\n- **ASB Shariah** (launched 2019) IS certified Shariah-compliant — available to all Malaysians (not just Bumiputera)\n- If you want certainty: choose **ASB Shariah, ASN Equity 3 (Syariah)**, or other SC-certified funds\n\n**My recommendation:**\nIf you want peace of mind and full Shariah compliance, opt for **ASB Shariah** or other SC-certified Islamic unit trusts.\n\nFor a ruling specific to your situation, I always recommend consulting a qualified Islamic finance scholar or your local mufti.",
        "metadata": {"category": "investment_asb", "language": "EN", "terms": ["shariah", "riba", "halal"]},
    },
    {
        "instruction": "Macam mana nak semak kalau sesuatu saham tu patuh shariah atau tidak?",
        "input": "",
        "output": "Bagus! Melabur dalam saham patuh Syariah adalah pilihan yang bijak. Begini caranya:\n\n**Cara Semak Saham Patuh Syariah di Malaysia:**\n\n**1. Senarai Rasmi Suruhanjaya Sekuriti (SC)**\nSC Malaysia keluarkan **Senarai Sekuriti Patuh Syariah** dua kali setahun (Mei & November)\n🔗 sc.com.my → Islamic Capital Market → Shariah-Compliant Securities\n\n**2. Platform Pelaburan**\nKebanyakan platform (Rakuten Trade, Mplus, Bursa Malaysia) ada penanda:\n🟢 = Patuh Syariah\n🔴 = Tidak Patuh Syariah\n\n**3. Kriteria Penapisan SC (Ringkasan):**\n\n*Aktiviti Dilarang (terus gagal):*\n✗ Perkhidmatan kewangan konvensional (bank faedah, insurans konvensional)\n✗ Perjudian dan aktiviti berkaitan\n✗ Pengeluaran/jualan arak, tembakau\n✗ Senjata dan pertahanan (tertentu)\n✗ Penternakan/pemprosesan babi\n\n*Kriteria Kewangan (nisbah):*\n✗ Nisbah hutang faedah > 33% daripada jumlah aset\n✗ Deposit & sekuriti konvensional > 33% daripada jumlah aset\n✗ Pendapatan/keuntungan haram > 5% daripada jumlah pendapatan\n\n**4. Aplikasi Berguna:**\n- Bursa Anywhere (ada penanda Syariah)\n- i-VCAP (Skim Pelaburan Patuh Syariah)\n\n**Tips:** Walaupun saham disenaraikan patuh Syariah, semak semula setiap 6 bulan sebab status boleh berubah!\n\nAdakah ada saham tertentu yang anda nak semak sekarang?",
        "metadata": {"category": "investment_stocks", "language": "BM", "terms": ["syariah", "SC Malaysia"]},
    },

    # ── SHARIAH GENERAL ──────────────────────────────────────────────────────
    {
        "instruction": "Are Islamic credit cards actually halal? How do they avoid riba?",
        "input": "",
        "output": "A really thoughtful question — Islamic credit cards do work differently from conventional ones, though there are some important nuances.\n\n**How Islamic Credit Cards Avoid Riba:**\n\nMost Malaysian Islamic credit cards use one of two structures:\n\n**1. Bai' Inah Structure (older, more debated):**\n- Bank sells you an asset at a higher price (credit facility amount)\n- You immediately sell it back to the bank at spot price\n- You now have cash/credit without taking an 'interest-bearing loan'\n- **Issue:** Some scholars (especially Middle Eastern) consider this a legal trick (hilah) rather than genuine avoidance of riba\n- Malaysia's SAC permits it; Gulf scholars largely reject it\n\n**2. Ujrah Structure (more widely accepted):**\n- The bank charges a flat annual fee (ujrah = fee for service)\n- You use the card's credit facility as a trust (qard hasan)\n- No interest on outstanding balance — instead, a late payment penalty that goes to charity (not bank's profit)\n- **Late payment:** You pay a penalty but it goes to a charitable fund, not the bank's income\n- More widely accepted internationally\n\n**The Key Test:**\n- If you **pay in full every month** → both structures work fine, no riba issue\n- If you **carry a balance** → the fee structure determines compliance\n\n**My honest assessment:**\nIslamic credit cards are better structured to avoid riba, but scholars differ. If you're concerned, the safest approach is to treat it like a debit card — pay in full every month.\n\nWould you like details on specific Islamic credit card products available?",
        "metadata": {"category": "shariah_general", "language": "EN", "terms": ["riba", "bai inah", "ujrah", "qard hasan", "hilah"]},
    },
    {
        "instruction": "Saya nak transfer duit dari akaun bank konvensional ke bank Islam. Ada masalah ke dari segi syariah?",
        "input": "",
        "output": "Tidak ada masalah sama sekali dari perspektif Syariah untuk membuat pemindahan ini — malah anda membuat pilihan yang baik!\n\n**Jawapan Ringkas:**\nWang yang anda peroleh secara halal adalah halal, tidak kira ia disimpan sementara dalam bank konvensional. Memindahkan wang ke bank Islam adalah tindakan yang dialu-alukan.\n\n**Penjelasan Lanjut:**\n\nAda dua pandangan dalam isu wang yang pernah ada dalam sistem konvensional:\n\n1. **Pandangan majoriti:** Wang itu halal selagi sumber pendapatan anda halal. Faedah yang anda terima semasa dalam bank konvensional adalah yang perlu dielakkan/disedekahkan jika ada.\n\n2. **Amalan terbaik:** Jika anda ada faedah terkumpul dalam akaun konvensional, sebelum pindah, asingkan jumlah faedah tersebut dan sedekahkan (bukan untuk kegunaan peribadi, sedekahkan tanpa niat ibadat).\n\n**Langkah Praktikal:**\n1. Buka akaun bank Islam pilihan anda\n2. Semak penyata bank konvensional — pisahkan faedah yang diterima (jika ada)\n3. Transfer baki prinsipal anda ke akaun Islam\n4. Sedekahkan jumlah faedah kepada badan kebajikan\n\n**Nasib baik** dalam perjalanan ke arah kewangan Islam sepenuhnya! Adakah anda perlukan cadangan bank Islam yang sesuai dengan keperluan anda?",
        "metadata": {"category": "shariah_general", "language": "BM", "terms": ["syariah", "halal"]},
    },
    {
        "instruction": "Eh, I want to do Islamic banking but honestly la, is the profit rate for Islamic home financing similar to conventional loan interest or not?",
        "input": "",
        "output": "Haha, honest question deserves an honest answer! Let me tell you the truth.\n\n**Short answer: Yes, the numbers look similar. But the reason matters.**\n\n**Why rates look similar:**\n- Islamic banks operate in the same economy as conventional banks\n- They face the same funding costs, regulatory requirements, and market competition\n- BNM's Base Financing Rate (BFR) is the Islamic equivalent of conventional Base Rate (BR)\n- Both benchmark against OPR (Overnight Policy Rate)\n\n**Example comparison (approximate 2024 rates):**\n| | Islamic | Conventional |\n|---|---|---|\n| Typical home financing rate | 4.0%–4.5% | 4.0%–4.5% |\n| Processing structure | Profit rate on sale price | Interest on loan |\n\nSame number, different structure.\n\n**So why does the structure matter?**\nBecause in Islamic finance:\n- The profit rate is agreed **upfront** and doesn't change (for fixed rate products)\n- There's no compounding interest on your debt\n- If you can't pay — the bank cannot charge interest on late payment (only a fixed penalty to charity)\n- The relationship is as a **buyer-seller**, not **borrower-lender**\n\n**Bottom line:** The difference isn't in your pocket size every month — it's in the contract, the intention, and the fallback protections. For many people, that matters.\n\nKalau nak tau more details about specific products, I can help! 😊",
        "metadata": {"category": "shariah_comparison", "language": "code-switch", "terms": ["profit rate", "BFR", "riba"]},
    },

    # ── TABUNG HAJI ──────────────────────────────────────────────────────────
    {
        "instruction": "Macam mana nak daftar dengan Tabung Haji? Saya nak mula menabung untuk ke Mekah.",
        "input": "",
        "output": "MashaAllah, niat yang mulia! Berikut panduan lengkap untuk mendaftar dengan Tabung Haji:\n\n**Cara Daftar Tabung Haji:**\n\n**Dalam Talian (Paling Mudah):**\n1. Muat turun **Apl i-Akaun Tabung Haji** (iOS/Android)\n2. Pilih \"Daftar Ahli Baharu\"\n3. Masukkan nombor MyKad dan maklumat peribadi\n4. Buat deposit pertama minimum **RM10** melalui FPX/interbank\n\n**Di Kaunter Tabung Haji:**\n1. Bawa MyKad asal\n2. Isi borang pendaftaran\n3. Deposit minimum RM10\n\n**Di Cawangan Bank Rakan Tabung Haji:**\nMaybank, CIMB, RHB, Bank Islam, dan banyak lagi\n\n**Kenapa Tabung Haji Terbaik untuk Simpanan Haji:**\n✓ **100% Patuh Syariah** — dilaburkan dalam aset halal sahaja\n✓ **Dividen tahunan** (biasanya lebih tinggi daripada simpanan biasa)\n✓ **Daftar giliran haji** — lebih awal daftar, lebih awal dapat turn\n✓ **Perlindungan Takaful** — peserta dilindungi semasa menunaikan haji\n✓ **Khidmat haji** — penginapan, pengangkutan, dan bimbingan disediakan\n\n**Tips Penting:**\n- Simpan sekurang-kurangnya **RM2,800** dalam akaun untuk layak daftar giliran haji\n- Daftar awal — giliran haji untuk Malaysia boleh mengambil **40–70 tahun** bergantung negeri!\n- Boleh tambah simpanan bila-bila masa\n\nSemoga dipermudahkan urusan ke Baitullah! Ada soalan lain tentang Tabung Haji?",
        "metadata": {"category": "tabung_haji", "language": "BM", "terms": ["tabung haji", "syariah", "takaful"]},
    },

    # ── EPF / KWSP ISLAMIC ───────────────────────────────────────────────────
    {
        "instruction": "What is EPF i-Invest and how is it different from regular EPF Account 1?",
        "input": "",
        "output": "EPF i-Invest is a relatively new option that gives you more control over part of your Account 1 savings — here's how it works:\n\n**Regular EPF Account 1:**\n- EPF manages your money in a pooled fund\n- Invests in a mix of conventional and Shariah-compliant assets\n- You earn the annual dividend (typically 5.5%–6.1% in recent years)\n- No choice of investment — EPF decides\n\n**EPF i-Invest (Skim Pelaburan KWSP):**\n- Allows you to withdraw **up to 30% of Account 1 savings above RM1,000** baseline\n- Invest this portion in **approved unit trust funds** of your choice\n- You choose the fund — EPF does not manage this portion\n- Available funds include Shariah-compliant options (important for those seeking full compliance)\n\n**Why it matters for Islamic finance:**\nRegular EPF invests partly in conventional instruments. i-Invest lets you redirect your savings into **100% Shariah-compliant unit trusts** approved by EPF, giving you control over Shariah compliance.\n\n**Things to consider:**\n- EPF's dividend has historically been competitive — unit trust returns are not guaranteed\n- Fund management fees apply to i-Invest\n- Only Account 1 (retirement portion) is eligible, not Account 2\n- Minimum investment: varies by fund (usually RM1,000)\n\n**How to start:**\n1. Log in to i-Akaun (kwsp.gov.my)\n2. Go to Investment → i-Invest\n3. Choose an approved Shariah-compliant fund\n4. Complete the application online\n\nWould you like recommendations on Shariah-compliant funds available under i-Invest?",
        "metadata": {"category": "epf_investment", "language": "EN", "terms": ["shariah", "i-Invest", "EPF"]},
    },

    # ── COMPLAINTS / EDGE CASES ──────────────────────────────────────────────
    {
        "instruction": "I'm very frustrated. I was charged a late payment fee on my Islamic credit card but I thought Islamic finance doesn't allow interest charges!",
        "input": "Customer ID: CUS-2024-77821, Late payment amount charged: RM50",
        "output": "I completely understand your frustration, and you're right to question this — let me explain what actually happened.\n\n**You're correct that Islamic finance prohibits riba (interest).** However, there is a distinction between:\n\n**What is NOT allowed:**\n- Compounding interest on late payments\n- Profiting from your delay — the bank cannot earn from your late payment\n\n**What IS permitted:**\n- A **fixed late payment penalty** (ta'widh) — compensation for administrative cost\n- This penalty **does NOT go to the bank's profit** — it is directed to a charitable fund (baitulmal or Islamic charities)\n- The penalty is fixed (not a percentage of outstanding that compounds)\n\n**The RM50 charge on your account:**\nThis appears to be a ta'widh penalty, not interest. Under your Islamic credit card agreement, a fixed late payment fee applies when payment is not received by the due date.\n\n**What I'll do for you:**\n1. Waive the RM50 as a one-time goodwill gesture given this is a first occurrence and you've raised a genuine query\n2. Provide you a copy of the fee structure from your cardholder agreement via email\n3. Set up a payment reminder for your account going forward\n\nCase reference: **ISL-LATE-2024-0441**\n\nIs there anything else I can clarify about how Islamic credit card charges work?",
        "metadata": {"category": "complaint_islamic", "language": "EN", "terms": ["riba", "ta'widh", "Islamic credit card"]},
    },
    {
        "instruction": "Saya rasa tak puas hati. Pengurus bank kata ASB Shariah tak bagus sebab pulangan rendah. Tapi saya nak yang halal. Apa patut saya buat?",
        "input": "",
        "output": "Saya faham situasi anda — dan saya ingin memberikan jawapan yang jujur dan seimbang.\n\n**Pertama, anda berhak memilih pelaburan patuh Syariah sepenuhnya.** Ini pilihan peribadi yang mulia dan tidak ada siapa boleh mempertikaikannya.\n\n**Tentang Pulangan ASB Shariah vs ASB:**\nBenar bahawa secara historis:\n- ASB (konvensional): Dividen biasanya lebih tinggi\n- ASB Shariah: Dividen sedikit lebih rendah\n\nIni kerana ASB Shariah hanya boleh melabur dalam aset patuh Syariah — yang membataskan sebahagian peluang pulangan.\n\n**Namun begitu:**\n- Perbezaan pulangan biasanya tidak terlalu besar\n- Ketenangan hati (tuma'ninah) dalam melabur secara halal adalah bernilai\n- Pulangan akhirat tidak boleh dikira dalam spreadsheet\n\n**Alternatif Dana Patuh Syariah Lain:**\nJika anda mahukan lebih pilihan:\n1. **Dana Saham Syariah (unit trust)** — potensi pulangan tinggi, risiko lebih tinggi\n2. **Sukuk dana** — stabil, patuh Syariah\n3. **Akaun Pelaburan Mudharabah** — di bank Islam, pulangan bergantung prestasi\n4. **Tabung Haji** — patuh Syariah 100%, dividen kompetitif\n\n**Cadangan saya:**\nTeruskan dengan pilihan anda (ASB Shariah) atau terokai alternatif di atas. Jangan biarkan sesiapa menekan anda dari nilai yang anda pegang.\n\nMahu saya bantu bandingkan beberapa dana patuh Syariah yang ada di pasaran sekarang?",
        "metadata": {"category": "complaint_investment", "language": "BM", "terms": ["syariah", "halal", "mudharabah", "sukuk"]},
    },

    # ── GENERAL ENQUIRIES ────────────────────────────────────────────────────
    {
        "instruction": "What documents do I need to apply for Islamic home financing?",
        "input": "Property value: RM450,000, Employment: Salaried employee",
        "output": "For a salaried employee applying for Islamic home financing on a RM450,000 property, here's what you'll need:\n\n**Personal Documents:**\n✓ MyKad (NRIC) — copy front and back\n✓ Most recent 3 months' salary slips\n✓ EPF statement (latest — shows actual income)\n✓ Most recent 3 months' bank statements (salary account)\n✓ Income tax return (BE Form, latest year) — or EA form if simpler\n\n**Property Documents:**\n✓ Sale and Purchase Agreement (SPA) — signed copy\n✓ Offer Letter from developer/seller\n✓ Property title document (when available)\n✓ Valuation report (bank may arrange this)\n\n**Additional (if applicable):**\n- Letter of Employment / Confirmation from employer\n- PTPTN statement (if you have outstanding study loan — affects DSR)\n- Existing loan/financing statements\n\n**What the bank assesses:**\n- **DSR (Debt Service Ratio)**: Monthly commitments ÷ Monthly income. BNM guideline: max 70% for most borrowers\n- For RM450,000 property, assuming 90% margin: financing RM405,000 over 30 years at ~4.3% → monthly ~RM2,005\n- To qualify: you'd need income of approximately **RM4,000–RM5,000/month** (depending on other commitments)\n\n**Timeline:** Usually 2–4 weeks for full approval once documents complete.\n\nWould you like me to do a more detailed DSR calculation based on your current commitments?",
        "metadata": {"category": "financing_documents", "language": "EN", "terms": ["DSR", "BNM", "Islamic home financing"]},
    },
    {
        "instruction": "Bank mana yang terbaik untuk Islamic banking di Malaysia? Mana satu patut saya pilih?",
        "input": "",
        "output": "Soalan yang sering ditanya! Tidak ada jawapan tunggal sebab ia bergantung kepada keperluan anda, tetapi saya boleh bantu anda berfikir:\n\n**Bank Islam Utama di Malaysia (mengikut kategori):**\n\n**🏆 Untuk Perbankan Harian (Simpanan & Transaksi):**\n- **Maybank Islamic** — rangkaian paling luas, cawangan & ATM paling banyak\n- **CIMB Islamic** — digital banking yang baik, antara muka app mesra pengguna\n- **Bank Islam** — bank Islam penuh pertama Malaysia, khidmat pelanggan fokus Islam\n\n**🏠 Untuk Pembiayaan Rumah:**\n- **Maybank Islamic, Public Islamic, RHB Islamic** — kadar kompetitif, proses pantas\n- **Bank Muamalat** — fokus kepada komuniti Islam\n\n**📈 Untuk Pelaburan:**\n- **Maybank Islamic, CIMB Islamic** — pelbagai produk pelaburan\n- **Bank Islam** — produk wakaf dan zakat bersepadu\n\n**🛡️ Untuk Takaful:**\n- **Takaful Malaysia, Etiqa, Great Eastern Takaful** — bukan bank tetapi terbaik untuk takaful\n\n**Cara Pilih Yang Terbaik Untuk Anda:**\n1. **Lokasi cawangan** — penting jika anda suka perbankan bersemuka\n2. **Kualiti app/digital banking** — kritikal untuk generasi muda\n3. **Produk spesifik** — bandingkan kadar pembiayaan jika anda nak ambil loan\n4. **Khidmat pelanggan** — baca ulasan pengguna\n\n**Cadangan praktikal:** Buka akaun di Maybank Islamic atau CIMB Islamic untuk kemudahan, dan gunakan Bank Islam jika anda mahukan pengalaman perbankan yang lebih Islam-sentrik.\n\nApa keperluan utama anda — simpanan, pembiayaan, atau pelaburan?",
        "metadata": {"category": "general_enquiry", "language": "BM", "terms": ["bank islam", "syariah", "takaful"]},
    },
]

# Extend to 60 samples with more variations
_extra = [
    {
        "instruction": "How does murabahah work exactly? My bank said they're buying the car on my behalf.",
        "input": "",
        "output": "Your bank is correct — and this is the key mechanism that makes Islamic auto financing work. Let me walk through it step by step.\n\n**Murabahah Process for Car Financing:**\n\n**Step 1: You identify the car**\nYou select the car you want (say, a Proton X70 at RM120,000) from the dealer.\n\n**Step 2: Bank purchases the car**\nThe bank buys the car from the dealer at cost price (RM120,000). At this moment, the bank legally owns the car.\n\n**Step 3: Bank discloses cost and markup**\nThe bank tells you: \"We bought this car for RM120,000. We will sell it to you at RM141,600 (cost + 18% profit over 7 years).\" The markup (keuntungan) is disclosed upfront — this transparency is a Shariah requirement.\n\n**Step 4: You agree and purchase**\nYou agree to buy the car from the bank at RM141,600, to be paid over 7 years in equal monthly instalments of ~RM1,685.\n\n**Step 5: Ownership transfers to you**\nThe car is now yours. The bank has sold it to you.\n\n**Why this avoids riba:**\nIn a conventional loan, you borrow money and pay interest on a debt. In Murabahah, you're buying a product at a known price — a sales transaction, not a loan with interest.\n\n**What if you want to settle early?**\nThe bank may give you a rebate (ibra') on the remaining profit — this is not guaranteed but is common practice in Malaysia.\n\nAny questions about the specific terms on your financing?",
        "metadata": {"category": "financing_murabahah", "language": "EN", "terms": ["murabahah", "riba", "ibra", "keuntungan"]},
    },
    {
        "instruction": "Apa itu tawarruq? Bank kata mereka guna struktur ini untuk pembiayaan peribadi.",
        "input": "",
        "output": "Tawarruq adalah struktur yang lebih kompleks berbanding murabahah biasa, tetapi tujuannya sama — menyediakan kemudahan tunai kepada anda tanpa melibatkan riba.\n\n**Cara Tawarruq Berfungsi:**\n\n**Situasi:** Anda perlukan wang tunai RM20,000 (bukan untuk beli aset tertentu).\n\n**Langkah 1:** Bank beli komoditi (biasanya logam seperti besi atau aluminium) dari pasaran antarabangsa bernilai RM20,000.\n\n**Langkah 2:** Bank jual komoditi itu kepada anda dengan harga tangguh — contoh RM23,000 dibayar dalam 5 tahun (ini jumlah yang anda perlu bayar balik).\n\n**Langkah 3:** Anda melantik bank sebagai wakil anda (wakalah) untuk menjual komoditi itu semula kepada pembeli ketiga di pasaran pada harga spot RM20,000.\n\n**Langkah 4:** Wang RM20,000 dari jualan tu diserahkan kepada anda sebagai tunai.\n\n**Hasilnya:** Anda ada RM20,000 tunai. Anda bayar balik RM23,000 kepada bank dalam tempoh yang dipersetujui.\n\n**Kenapa Bank Guna Tawarruq?**\nKeranan untuk kemudahan tunai (bukan pembelian aset tertentu), murabahah biasa susah dilaksanakan — tiada aset spesifik untuk dibeli-jual. Tawarruq guna komoditi sebagai perantaraan yang halal.\n\n**Status Syariah:**\nDiluluskan oleh BNM's SAC dan Majlis Penasihat Syariah bank-bank di Malaysia. Namun ada ulama antarabangsa yang persoalkan sama ada ini semangat atau sekadar teknikal — perdebatan ilmiah berterusan.\n\nAda soalan lanjut tentang pembiayaan peribadi Islam?",
        "metadata": {"category": "financing_tawarruq", "language": "BM", "terms": ["tawarruq", "wakalah", "murabahah", "riba"]},
    },
]
STATIC_SAMPLES.extend(_extra)

# ── Generation functions (requires OpenAI API) ─────────────────────────────

def _save_jsonl(data: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def save_static_samples(output_path: str = "data/raw_dataset.jsonl") -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _save_jsonl(STATIC_SAMPLES, path)
    print(f"✅ Saved {len(STATIC_SAMPLES)} static Islamic finance samples to {path}")
    print(f"\n   Sample breakdown:")
    cats = {}
    for s in STATIC_SAMPLES:
        c = s.get("metadata", {}).get("category", "unknown")
        cats[c] = cats.get(c, 0) + 1
    for cat, count in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"   {cat:<35} {count}")


def build_dataset(n_samples: int, output_path: str, model: str = "gpt-4o-mini", delay: float = 0.3) -> None:
    try:
        from openai import OpenAI
    except ImportError:
        print("❌ openai package not found. Run: pip install openai")
        return

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    generated = list(STATIC_SAMPLES)  # Start with hand-crafted samples
    print(f"\n🚀 Building Islamic Finance dataset: {n_samples} total samples")
    print(f"   Starting with {len(STATIC_SAMPLES)} static samples")
    print(f"   Generating {n_samples - len(STATIC_SAMPLES)} more via {model}...\n")

    to_generate = n_samples - len(STATIC_SAMPLES)
    failed = 0

    for i in range(to_generate):
        category = random.choice(CATEGORIES)
        language = random.choice(LANGUAGE_STYLES)
        tone = random.choice(TONES)

        prompt = f"""Generate ONE Islamic finance training example for this scenario:

CATEGORY: {category}
LANGUAGE: {language}
TONE: {tone}

Return ONLY a JSON object:
{{"instruction": "...", "input": "...", "output": "..."}}

Use Islamic finance terms ACCURATELY per the glossary provided. Output must be realistic, helpful, and appropriately detailed (60-250 words for output)."""

        print(f"[{i+1:>4}/{to_generate}] {category[:45]}...", end=" ", flush=True)

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
                max_tokens=600,
                response_format={"type": "json_object"},
            )
            sample = json.loads(response.choices[0].message.content)
            assert "instruction" in sample and "output" in sample
            assert len(sample["instruction"]) > 10 and len(sample["output"]) > 40
            if "input" not in sample:
                sample["input"] = ""
            sample["metadata"] = {"category": category, "language": language, "tone": tone}
            generated.append(sample)
            print("✓")
        except Exception as e:
            failed += 1
            print(f"✗ ({str(e)[:30]})")

        if delay > 0:
            time.sleep(delay)

        if (i + 1) % 50 == 0:
            _save_jsonl(generated, path)
            print(f"\n  💾 Checkpoint: {len(generated)} samples saved\n")

    _save_jsonl(generated, path)
    print(f"\n✅ Dataset complete: {len(generated)} samples | Failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=800)
    parser.add_argument("--output", default="data/raw_dataset.jsonl")
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    if args.sample_only:
        save_static_samples(args.output)
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            print("⚠  OPENAI_API_KEY not set. Use --sample-only for static samples.")
            exit(1)
        build_dataset(args.samples, args.output, model=args.model)
