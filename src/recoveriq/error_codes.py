"""
Gateway response code catalog.

Real acquirers and PSPs do not return a tidy failure reason. They return a
numeric or alphanumeric code plus a free-text message, and the mapping from
code to actual cause differs by provider. Some codes are genuinely ambiguous:
ISO-8583 `05` ("do not honour") is the industry's shrug emoji and covers
insufficient funds, risk declines, and issuer policy blocks alike.

This module models that mess. It is the input side of the classification
problem: given a code, a message, and transaction context, recover the true
cause.

Codes here are drawn from ISO-8583 (cards) and the NPCI UPI error spec.
"""

from __future__ import annotations

from dataclasses import dataclass

from .taxonomy import FailureCause, Rail


@dataclass(frozen=True)
class ErrorCode:
    """
    One provider response code.

    Attributes:
        code: The literal string an acquirer returns.
        causes: Causes this code can represent, with relative likelihood.
            More than one entry means the code is ambiguous and cannot be
            resolved by lookup alone.
        rails: Rails on which this code can appear.
        provider: Which acquirer family emits it. Codes are not portable
            across providers, which is half the reason this problem is hard.
    """

    code: str
    causes: dict[FailureCause, float]
    rails: tuple[Rail, ...]
    provider: str

    @property
    def is_ambiguous(self) -> bool:
        return len(self.causes) > 1


CARD_RAILS = (Rail.CARD,)
BANK_RAILS = (Rail.NETBANKING, Rail.EMANDATE)
UPI_RAILS = (Rail.UPI,)
WALLET_RAILS = (Rail.WALLET,)

ERROR_CODES: tuple[ErrorCode, ...] = (
    # --- ISO-8583 card decline codes -------------------------------------
    ErrorCode("51", {FailureCause.INSUFFICIENT_FUNDS: 1.0}, CARD_RAILS, "iso8583"),
    ErrorCode("54", {FailureCause.CARD_EXPIRED: 1.0}, CARD_RAILS, "iso8583"),
    ErrorCode("14", {FailureCause.INVALID_INSTRUMENT: 1.0}, CARD_RAILS, "iso8583"),
    ErrorCode("61", {FailureCause.LIMIT_EXCEEDED: 1.0}, CARD_RAILS, "iso8583"),
    ErrorCode("65", {FailureCause.LIMIT_EXCEEDED: 1.0}, CARD_RAILS, "iso8583"),
    ErrorCode("91", {FailureCause.BANK_DOWNTIME: 1.0}, CARD_RAILS + BANK_RAILS, "iso8583"),
    ErrorCode("96", {FailureCause.GATEWAY_TIMEOUT: 0.8, FailureCause.BANK_DOWNTIME: 0.2},
              CARD_RAILS + BANK_RAILS, "iso8583"),
    ErrorCode("62", {FailureCause.ISSUER_RISK_DECLINE: 1.0}, CARD_RAILS, "iso8583"),
    ErrorCode("57", {FailureCause.ISSUER_RISK_DECLINE: 1.0}, CARD_RAILS, "iso8583"),
    # The overloaded one. Resolving this correctly is most of the job.
    ErrorCode(
        "05",
        {
            FailureCause.INSUFFICIENT_FUNDS: 0.44,
            FailureCause.ISSUER_RISK_DECLINE: 0.31,
            FailureCause.LIMIT_EXCEEDED: 0.14,
            FailureCause.INVALID_INSTRUMENT: 0.11,
        },
        CARD_RAILS,
        "iso8583",
    ),
    ErrorCode(
        "01",
        {FailureCause.ISSUER_RISK_DECLINE: 0.55, FailureCause.INSUFFICIENT_FUNDS: 0.45},
        CARD_RAILS,
        "iso8583",
    ),
    # --- 3DS / authentication --------------------------------------------
    ErrorCode("3DS_ABANDONED", {FailureCause.OTP_DROPOFF: 1.0}, CARD_RAILS, "acs"),
    ErrorCode("3DS_TIMEOUT", {FailureCause.OTP_DROPOFF: 0.72, FailureCause.GATEWAY_TIMEOUT: 0.28},
              CARD_RAILS, "acs"),
    ErrorCode("AUTH_NOT_COMPLETED", {FailureCause.OTP_DROPOFF: 1.0}, CARD_RAILS + BANK_RAILS, "acs"),
    # --- NPCI UPI codes ---------------------------------------------------
    ErrorCode("Z9", {FailureCause.INSUFFICIENT_FUNDS: 1.0}, UPI_RAILS, "npci"),
    ErrorCode("Z6", {FailureCause.LIMIT_EXCEEDED: 1.0}, UPI_RAILS, "npci"),
    ErrorCode("ZM", {FailureCause.OTP_DROPOFF: 1.0}, UPI_RAILS, "npci"),
    ErrorCode("ZA", {FailureCause.UPI_COLLECT_EXPIRED: 1.0}, UPI_RAILS, "npci"),
    ErrorCode("BT", {FailureCause.GATEWAY_TIMEOUT: 0.6, FailureCause.UPI_COLLECT_EXPIRED: 0.4},
              UPI_RAILS, "npci"),
    ErrorCode("U30", {FailureCause.BANK_DOWNTIME: 0.5, FailureCause.INSUFFICIENT_FUNDS: 0.5},
              UPI_RAILS, "npci"),
    ErrorCode("U69", {FailureCause.BANK_DOWNTIME: 1.0}, UPI_RAILS, "npci"),
    ErrorCode("U16", {FailureCause.ISSUER_RISK_DECLINE: 1.0}, UPI_RAILS, "npci"),
    ErrorCode("ZH", {FailureCause.INVALID_INSTRUMENT: 1.0}, UPI_RAILS, "npci"),
    ErrorCode("XH", {FailureCause.BANK_DOWNTIME: 1.0}, UPI_RAILS, "npci"),
    # --- Netbanking / mandate --------------------------------------------
    ErrorCode("NB_SESSION_EXPIRED", {FailureCause.OTP_DROPOFF: 1.0}, BANK_RAILS, "netbanking"),
    ErrorCode("NB_HOST_DOWN", {FailureCause.BANK_DOWNTIME: 1.0}, BANK_RAILS, "netbanking"),
    ErrorCode("MANDATE_INACTIVE", {FailureCause.MANDATE_FAILURE: 1.0}, (Rail.EMANDATE,), "nach"),
    ErrorCode("MANDATE_REJECTED",
              {FailureCause.MANDATE_FAILURE: 0.7, FailureCause.INSUFFICIENT_FUNDS: 0.3},
              (Rail.EMANDATE,), "nach"),
    ErrorCode("DEBIT_FAILED",
              {FailureCause.INSUFFICIENT_FUNDS: 0.65, FailureCause.MANDATE_FAILURE: 0.35},
              (Rail.EMANDATE,), "nach"),
    # --- Wallet -----------------------------------------------------------
    ErrorCode("WLT_LOW_BALANCE", {FailureCause.INSUFFICIENT_FUNDS: 1.0}, WALLET_RAILS, "wallet"),
    ErrorCode("WLT_KYC_LIMIT", {FailureCause.LIMIT_EXCEEDED: 1.0}, WALLET_RAILS, "wallet"),
    ErrorCode("WLT_UNAVAILABLE", {FailureCause.BANK_DOWNTIME: 1.0}, WALLET_RAILS, "wallet"),
    ErrorCode("WLT_ACCOUNT_INVALID", {FailureCause.INVALID_INSTRUMENT: 1.0}, WALLET_RAILS, "wallet"),
    # --- Generic catch-alls, the ones that tell you nothing ---------------
    ErrorCode(
        "GATEWAY_ERROR",
        {
            FailureCause.GATEWAY_TIMEOUT: 0.55,
            FailureCause.BANK_DOWNTIME: 0.30,
            FailureCause.ISSUER_RISK_DECLINE: 0.15,
        },
        tuple(Rail),
        "generic",
    ),
    ErrorCode(
        "UNKNOWN",
        {
            FailureCause.GATEWAY_TIMEOUT: 0.30,
            FailureCause.INSUFFICIENT_FUNDS: 0.25,
            FailureCause.BANK_DOWNTIME: 0.20,
            FailureCause.ISSUER_RISK_DECLINE: 0.15,
            FailureCause.INVALID_INSTRUMENT: 0.10,
        },
        tuple(Rail),
        "generic",
    ),
)

CODE_INDEX: dict[str, ErrorCode] = {ec.code: ec for ec in ERROR_CODES}


def codes_for(cause: FailureCause, rail: Rail) -> list[tuple[ErrorCode, float]]:
    """
    Codes that could be emitted for a true cause on a given rail.

    Returns (code, weight) pairs where weight is how strongly that code
    indicates this cause. Used by the generator to pick a plausible code.
    """
    out = []
    for ec in ERROR_CODES:
        if rail in ec.rails and cause in ec.causes:
            out.append((ec, ec.causes[cause]))
    return out


# Free-text messages. Deliberately inconsistent: different providers phrase the
# same condition differently, some are truncated, some are unhelpfully generic.
# The classifier's text tier has to cope with all of it.
MESSAGE_TEMPLATES: dict[FailureCause, tuple[str, ...]] = {
    FailureCause.INSUFFICIENT_FUNDS: (
        "Insufficient funds in account",
        "insufficient balance",
        "Not sufficient funds",
        "Your account does not have enough balance",
        "NSF - declined",
        "acct bal low",
        "Transaction declined due to low balance",
    ),
    FailureCause.BANK_DOWNTIME: (
        "Issuer bank is currently unavailable",
        "Bank server down",
        "issuer unavailable, please retry later",
        "Remote host not responding",
        "PSP is temporarily unreachable",
        "bank host timeout",
        "Beneficiary bank offline",
    ),
    FailureCause.UPI_COLLECT_EXPIRED: (
        "Collect request expired",
        "User did not approve the request in time",
        "collect req timed out",
        "Payment request expired without action",
        "Mandate collect expired",
    ),
    FailureCause.OTP_DROPOFF: (
        "Customer did not complete authentication",
        "OTP not entered",
        "3DS authentication abandoned by user",
        "auth session expired",
        "MPIN entry incomplete",
        "User cancelled at authentication step",
    ),
    FailureCause.CARD_EXPIRED: (
        "Card has expired",
        "expired card",
        "Card validity date passed",
        "EXPIRED_CARD",
    ),
    FailureCause.INVALID_INSTRUMENT: (
        "Invalid card number",
        "invalid vpa",
        "Card details incorrect",
        "Account number does not exist",
        "Invalid beneficiary account",
        "bad instrument",
    ),
    FailureCause.GATEWAY_TIMEOUT: (
        "Request timed out",
        "Gateway did not respond",
        "upstream timeout",
        "Connection reset by peer",
        "Processing error, please retry",
        "TIMEOUT",
    ),
    FailureCause.ISSUER_RISK_DECLINE: (
        "Transaction declined by issuer",
        "Do not honour",
        "declined - risk",
        "Suspected fraudulent transaction",
        "Transaction not permitted to cardholder",
        "Card restricted by issuer",
    ),
    FailureCause.LIMIT_EXCEEDED: (
        "Transaction limit exceeded",
        "Daily limit reached",
        "exceeds withdrawal amount limit",
        "Per transaction limit breached",
        "KYC limit exceeded for this wallet",
    ),
    FailureCause.MANDATE_FAILURE: (
        "Mandate not active",
        "e-mandate rejected by bank",
        "mandate expired",
        "Debit mandate not registered",
        "NACH presentation failed",
    ),
}

# Messages so generic they carry no signal at all. Roughly one failure in eight
# gets one of these, which puts a hard ceiling on any text-only classifier.
UNINFORMATIVE_MESSAGES: tuple[str, ...] = (
    "Transaction failed",
    "Payment could not be processed",
    "Error",
    "declined",
    "-",
    "",
    "Please try again",
    "Something went wrong",
)
