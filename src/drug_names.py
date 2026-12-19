def format_drug_name(drug_name: str, generic_name: str | None) -> str:
    """
    One display name for a label, used both in embedding headers and in the
    sources shown to the LLM, so both see the same name.
    "Acetaminophen (equate pain reliever)", or just the drug name when the
    generic name is missing or the same.
    """
    drug_name = drug_name.strip()
    if generic_name and generic_name.strip().lower() != drug_name.lower():
        return f"{generic_name.strip()} ({drug_name})"
    return drug_name