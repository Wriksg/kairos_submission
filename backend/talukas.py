import re

# district -> (short code, talukas), exactly as in the KAIROS architecture document
DISTRICTS = {
    "Chhatrapati Sambhajinagar": ("csn", [
        "Aurangabad", "Kannad", "Sillod", "Vaijapur", "Gangapur",
        "Paithan", "Soegaon", "Phulambri", "Khuldabad"]),
    "Jalna": ("jal", [
        "Jalna", "Bhokardan", "Jafrabad", "Badnapur", "Ambad",
        "Ghansawangi", "Partur", "Mantha"]),
    "Parbhani": ("par", [
        "Parbhani", "Gangakhed", "Jintur", "Sailu", "Pathri",
        "Purna", "Manwath", "Sonpeth", "Palam"]),
    "Hingoli": ("hin", [
        "Hingoli", "Basmath", "Kalamnuri", "Sengaon", "Aundha Nagnath"]),
    "Beed": ("bee", [
        "Beed", "Georai", "Majalgaon", "Ambajogai", "Kaij", "Parli",
        "Ashti", "Patoda", "Dharur", "Shirur Kasar", "Wadwani"]),
    "Nanded": ("nan", [
        "Nanded", "Kinwat", "Hadgaon", "Deglur", "Mukhed", "Biloli",
        "Kandhar", "Loha", "Bhokar", "Umri", "Mudkhed", "Ardhapur",
        "Himayatnagar", "Mahur", "Naigaon", "Dharmabad"]),
    "Latur": ("lat", [
        "Latur", "Ausa", "Nilanga", "Udgir", "Ahmadpur", "Chakur",
        "Renapur", "Deoni", "Jalkot", "Shirur Anantpal"]),
    "Dharashiv": ("dha", [
        "Dharashiv", "Tuljapur", "Umarga", "Kalamb", "Paranda",
        "Bhum", "Washi", "Lohara"]),
}


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


TALUKAS = []
for district, (code, names) in DISTRICTS.items():
    for name in names:
        TALUKAS.append({
            "taluka_id": f"{code}-{_slug(name)}",
            "taluka_name": name,
            "district_name": district,
        })

TALUKA_IDS = {t["taluka_id"] for t in TALUKAS}

# Safety check: stops the server at startup if the list is wrong
assert len(TALUKAS) == 76, f"Expected 76 talukas, got {len(TALUKAS)}"
assert len(TALUKA_IDS) == 76, "Duplicate taluka_id found"