"""Readable names for banks and complaint teams, shared by the app and charts."""

BANK_NAMES = {
    "JPMORGAN CHASE & CO.": "JPMorgan Chase",
    "CAPITAL ONE FINANCIAL CORPORATION": "Capital One",
    "CITIBANK, N.A.": "Citibank",
    "BANK OF AMERICA, NATIONAL ASSOCIATION": "Bank of America",
    "WELLS FARGO & COMPANY": "Wells Fargo",
    "SYNCHRONY FINANCIAL": "Synchrony",
    "Chime Financial Inc": "Chime",
    "AMERICAN EXPRESS COMPANY": "American Express",
    "NAVY FEDERAL CREDIT UNION": "Navy Federal",
    "Block, Inc.": "Block (Cash App)",
    "U.S. BANCORP": "U.S. Bank",
    "DISCOVER BANK": "Discover",
    "Bread Financial Holdings, Inc.": "Bread Financial",
    "GOLDMAN SACHS BANK USA": "Goldman Sachs (Apple Card)",
    "TD BANK US HOLDING COMPANY": "TD Bank",
    "BARCLAYS BANK DELAWARE": "Barclays",
    "SOFI TECHNOLOGIES, INC.": "SoFi",
    "TRUIST FINANCIAL CORPORATION": "Truist",
    "PNC Bank N.A.": "PNC",
    "UNITED SERVICES AUTOMOBILE ASSOCIATION": "USAA",
    "Paypal Holdings, Inc": "PayPal",
    "CITIZENS FINANCIAL GROUP, INC.": "Citizens",
    "CLGF Holdco 1, LLC": "CLGF Holdco 1 (Credit One)",
    "HUNTINGTON NATIONAL BANK, THE": "Huntington",
    "BMO BANK NATIONAL ASSOCIATION": "BMO",
    "ALLY FINANCIAL INC.": "Ally",
    "FIFTH THIRD FINANCIAL CORPORATION": "Fifth Third",
    "Early Warning Services, LLC": "Early Warning (Zelle)",
    "ROBINHOOD MARKETS INC.": "Robinhood",
}

ISSUE_NAMES = {
    "Problem with a purchase shown on your statement": "Disputed purchase",
    "Problem with a company's investigation into an existing problem": "Investigation of a problem",
    "Advertising and marketing, including promotional offers": "Advertising & promotions",
    "Problem with a lender or other company charging your account": "Another company charging the account",
    "Problem caused by your funds being low": "Low funds / overdraft",
    "Other features, terms, or problems": "Other card terms & features",
    "Incorrect information on your report": "Wrong info on credit report",
}


def bank(name):
    return BANK_NAMES.get(name, str(name).title())


def issue(name):
    return ISSUE_NAMES.get(name, name)


def team(label):
    """'Credit card: Fees or interest' -> 'Card: Fees or interest'"""
    product, _, iss = str(label).partition(": ")
    short = "Card" if product == "Credit card" else "Bank account"
    return f"{short}: {issue(iss)}"
