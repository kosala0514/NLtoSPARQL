import re
from script import answer_question

# ==========================================
# 1. THE BENCHMARK DATASET (Queries Only)
# ==========================================
BENCHMARK_DATA = [
    {
        "question": "What was the FFMC index on 2012/08/27?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
            SELECT ?value WHERE { 
                ?obs a ffonto:WeatherObservation ; 
                     ffonto:hasTemporalExtent/ffonto:hasDate "2012-08-27"^^xsd:date ; 
                     ffonto:hasWeatherObservation ?record . 
                ?record a ffonto:FireWeatherRecord ; 
                        ffonto:FFMC ?value . 
            }
        """
    },
    {
        "question": "What was the temperature (°C) on 2012-08-27 in Bejaia region?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
            PREFIX schema1: <http://schema.org/>
            SELECT ?value WHERE { 
                ?obs a ffonto:WeatherObservation ; 
                     ffonto:hasTemporalExtent/ffonto:hasDate "2012-08-27"^^xsd:date ; 
                     ffonto:hasResult ?res . 
                ?obs ffonto:hasSpatialExtent/ffonto:hasSite ?site .
                FILTER(CONTAINS(LCASE(STR(?site)), "bejaia"))
                
                ?res a ffonto:MeasurementResult ; 
                     ffonto:observedProperty ffonto:temperature ; 
                     schema1:value ?value . 
            }
        """
    },
    {
        "question": "Are firefighters in close proximity to the flames?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            SELECT ?imageId WHERE { 
                ?obs a ffonto:ImageObservation ; 
                     ffonto:imageId ?imageId ;
                     ffonto:hasAnnotation ?anno . 
                ?anno a ffonto:TextAnnotation ; 
                      ffonto:text ?captionText . 
                FILTER(CONTAINS(LCASE(STR(?captionText)), "firefighters"))
                FILTER(CONTAINS(LCASE(STR(?captionText)), "flames"))
            }
        """
    },
    {
        "question": "Are firefighters performing mop-up (smoke but no open flame)?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            SELECT ?imageId WHERE { 
                ?obs a ffonto:ImageObservation ; 
                     ffonto:imageId ?imageId ;
                     ffonto:hasAnnotation ?anno . 
                ?anno a ffonto:TextAnnotation ; 
                      ffonto:text ?captionText . 
                FILTER(CONTAINS(LCASE(STR(?captionText)), "mop-up"))
            }
        """
    },
    {
        "question": "Does the caption imply windy conditions (e.g., “billowing”)?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            SELECT ?imageId WHERE { 
                ?obs a ffonto:ImageObservation ; 
                     ffonto:imageId ?imageId ;
                     ffonto:hasAnnotation ?anno . 
                ?anno a ffonto:TextAnnotation ; 
                      ffonto:text ?captionText . 
                FILTER(CONTAINS(LCASE(STR(?captionText)), "billowing") || CONTAINS(LCASE(STR(?captionText)), "wind"))
            }
        """
    },
    {
        "question": "Are crown fires visible?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            SELECT ?imageId WHERE { 
                ?obs a ffonto:ImageObservation ; 
                     ffonto:imageId ?imageId ;
                     ffonto:hasAnnotation ?anno . 
                ?anno a ffonto:TextAnnotation ; 
                      ffonto:text ?captionText . 
                FILTER(CONTAINS(LCASE(STR(?captionText)), "crown fire"))
            }
        """
    },
    {
        "question": "Do multiple images share this fire event?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            SELECT ?event (COUNT(?obs) as ?imageCount) WHERE { 
                ?obs a ffonto:ImageObservation ; 
                     ffonto:imageId ?imageId ;
                     ffonto:isObservationOf ?event . 
                ?event a ffonto:ForestFire . 
            } GROUP BY ?event HAVING(COUNT(?obs) > 1)
        """
    },
    {
        "question": "Is “explosion” detected in the clip?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            SELECT ?audioURI WHERE { 
                ?obs a ffonto:AudioObservation ; 
                     ffonto:hasResult ?result ;
                     ffonto:hasMediaAsset ?asset .
                
                ?result a ffonto:DetectionResult ; 
                        ffonto:rawLabel ?rawLabel ; 
                        ffonto:labelConfidence ?conf ; 
                        ffonto:modelName ?model . 
                
                ?asset a ffonto:MediaAsset ;
                       ffonto:mediaURI ?audioURI .
                       
                FILTER(CONTAINS(LCASE(STR(?rawLabel)), "explosion"))
            }
        """
    },
    {
        "question": "Which audio model was used (name/URL)?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            SELECT DISTINCT ?model WHERE { 
                ?obs a ffonto:AudioObservation ; 
                     ffonto:hasResult ?result . 
                ?result a ffonto:DetectionResult ; 
                        ffonto:rawLabel ?rawLabel ; 
                        ffonto:labelConfidence ?conf ; 
                        ffonto:modelName ?model . 
            }
        """
    },
    {
        "question": "Which predicted labels exist and what are their confidence values?",
        "golden_query": """
            PREFIX ffonto: <http://example.org/ffonto#>
            SELECT ?rawLabel ?conf WHERE { 
                ?obs a ffonto:AudioObservation ; 
                     ffonto:hasResult ?result . 
                ?result a ffonto:DetectionResult ; 
                        ffonto:rawLabel ?rawLabel ; 
                        ffonto:labelConfidence ?conf ; 
                        ffonto:modelName ?model . 
            }
        """
    }
]

# ==========================================
# 2. EVALUATION HELPERS
# ==========================================
def normalize_sparql(query: str) -> str:
    """Removes extra spaces, newlines, and makes lowercase to compare queries robustly."""
    if not query:
        return ""
    # Remove PREFIX declarations before comparing so we just compare the core logic
    query_body = re.sub(r'PREFIX\s+.*?>', '', query, flags=re.IGNORECASE)
    # Convert to lowercase and replace multiple spaces/newlines with a single space
    normalized = re.sub(r'\s+', ' ', query_body.lower().strip())
    return normalized

# ==========================================
# 3. MAIN VALIDATION LOOP
# ==========================================
def run_validation():
    print("="*60)
    print("🚀 STARTING SPARQL GENERATION VALIDATION (Syntax Only)")
    print("="*60)
    
    exact_match_score = 0
    valid_queries = 0
    
    for i, item in enumerate(BENCHMARK_DATA):
        question = item["question"]
        golden_query_norm = normalize_sparql(item["golden_query"])
        
        print(f"\n[{i+1}/{len(BENCHMARK_DATA)}] Q: {question}")
        
        # 1. Run the question through your main pipeline
        out = answer_question(question)
        generated_sparql = out.get("sparql", "")
        generated_sparql_norm = normalize_sparql(generated_sparql)
        
        # 2. Evaluate Query Accuracy (Exact Match)
        if generated_sparql_norm == golden_query_norm:
            exact_match_score += 1
            print("  ✅ SPARQL Match: EXACT MATCH")
        else:
            print("  ❌ SPARQL Match: FAILED")
            print("\n     --- [EXPECTED GOLDEN QUERY] ---")
            print(f"     {golden_query_norm}")
            print("\n     --- [GENERATED LLM QUERY] ---")
            print(f"     {generated_sparql_norm}\n")
            
        valid_queries += 1
        
    # ==========================================
    # 4. FINAL REPORT
    # ==========================================
    if valid_queries > 0:
        em_percentage = (exact_match_score / valid_queries) * 100
        
        print("\n" + "="*60)
        print("📊 FINAL GENERATION RESULTS")
        print("="*60)
        print(f"Total Questions Evaluated: {valid_queries}")
        print(f"SPARQL Exact Match (EM):   {em_percentage:.1f}%")
        print("="*60)

if __name__ == "__main__":
    run_validation()