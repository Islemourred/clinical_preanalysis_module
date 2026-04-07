import re
import unidecode

class ClinicalTextCleaner:
    """
    Professional Data Pre-Processing Module for Clinical NLP.
    Handles the messy realities of Electronic Medical Records (EMRs).
    """

    def __init__(self):
        # Regex patterns commonly found in EMRs (like MIMIC)
        self.de_id_pattern = re.compile(r'\[\*\*.*?\*\*\]')  # Removes MIMIC [**Name**] tags
        self.emr_artifacts = re.compile(r'(_{2,}|-{2,}|\*{2,})') # Removes "____" or "*****" separators
        self.multiple_spaces = re.compile(r'\s+')
        self.special_chars = re.compile(r'[^\w\s\.\,\;\:\-\/\(\)\%\+]')

    def clean_text(self, text: str) -> str:
        """
        Executes a pipeline of cleaning steps perfectly suited for Transformers (ClinicalBERT).
        """
        if not text or not isinstance(text, str):
            return ""

        # 1. Normalize Unicode (e.g., convert "œ" to "oe", normalizes weird quotes)
        text = unidecode.unidecode(text)

        # 2. Remove PHI / De-identification tags (like MIMIC-III tags)
        text = self.de_id_pattern.sub(' [REDACTED] ', text)

        # 3. Strip EMR visual separators (e.g., "---------------")
        text = self.emr_artifacts.sub(' ', text)

        # 4. Remove weird non-ascii special characters (but keep clinical punctuation like %, +, /)
        text = self.special_chars.sub(' ', text)

        # 5. Fix multi-line breaks (often breaks sentence tokenizers)
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        # We collapse 3+ newlines into a max of 2.
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 6. Collapse excessive whitespace
        text = self.multiple_spaces.sub(' ', text)

        # 7. Final strip
        return text.strip()

if __name__ == "__main__":
    # Test the cleaner
    cleaner = ClinicalTextCleaner()
    messy_text = "Patient [**John Doe**] admitted on [**2122-04-15**]... \n\n\n\n\n   Pt suffers from œdema. \n--- \n ***END***      "
    print("MESSY:\n", messy_text)
    print("\nCLEAN:\n", cleaner.clean_text(messy_text))
