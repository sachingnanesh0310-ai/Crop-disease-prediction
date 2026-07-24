"""
disease_info.py

Static knowledge base mapping a predicted class name to human-readable
information shown on the results page: description, causes, prevention,
and treatment. This is placeholder content for a handful of common
PlantVillage classes -- extend this dict to cover every class your
trained model actually outputs (should match class_indices.json keys).
"""

DISEASE_INFO = {
    "Tomato___Early_blight": {
        "display_name": "Tomato - Early Blight",
        "description": "A fungal disease causing dark, concentric-ringed spots on lower leaves.",
        "causes": "Caused by the fungus Alternaria solani, favored by warm, humid conditions.",
        "prevention": [
            "Rotate crops; avoid planting tomatoes in the same soil each year",
            "Space plants for good airflow",
            "Avoid overhead watering",
            "Remove and destroy infected plant debris",
        ],
        "treatment": "Apply a copper-based or chlorothalonil fungicide at the first sign of spots; remove heavily infected leaves.",
    },
    "Tomato___Late_blight": {
        "display_name": "Tomato - Late Blight",
        "description": "A fast-spreading disease causing large, water-soaked lesions on leaves and fruit.",
        "causes": "Caused by the oomycete Phytophthora infestans, spreads rapidly in cool, wet weather.",
        "prevention": [
            "Use certified disease-free seed/transplants",
            "Avoid overhead irrigation",
            "Destroy volunteer potato/tomato plants",
        ],
        "treatment": "Apply fungicides preventatively in high-risk weather; remove and destroy infected plants promptly.",
    },
    "Tomato___healthy": {
        "display_name": "Tomato - Healthy",
        "description": "No visible signs of disease detected.",
        "causes": "N/A",
        "prevention": ["Continue routine monitoring and good field hygiene."],
        "treatment": "No treatment needed.",
    },
    "Potato___Early_blight": {
        "display_name": "Potato - Early Blight",
        "description": "Fungal disease producing target-like brown spots on older leaves.",
        "causes": "Caused by Alternaria solani; worsened by plant stress and warm, humid weather.",
        "prevention": ["Rotate crops", "Maintain balanced soil fertility", "Avoid leaf wetness"],
        "treatment": "Apply recommended fungicide program; remove infected foliage.",
    },
    "Corn_(maize)___Common_rust_": {
        "display_name": "Corn (Maize) - Common Rust",
        "description": "Reddish-brown pustules appear on both leaf surfaces.",
        "causes": "Caused by the fungus Puccinia sorghi, spread by windborne spores.",
        "prevention": ["Plant rust-resistant hybrids", "Monitor fields during humid periods"],
        "treatment": "Fungicide application if infection is severe and detected early in the season.",
    },
    # TODO: add an entry for every remaining class in your trained model
    # once training is complete (see class_indices.json for the full list).
}

FALLBACK_INFO = {
    "display_name": "Unknown class",
    "description": "No information available for this class yet.",
    "causes": "N/A",
    "prevention": ["Add this class to disease_info.py"],
    "treatment": "N/A",
}


def get_disease_info(class_name: str) -> dict:
    return DISEASE_INFO.get(class_name, FALLBACK_INFO)
