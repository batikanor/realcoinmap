import streamlit as st
from SPARQLWrapper import SPARQLWrapper, JSON, POST
import json
import pandas as pd
import requests

# --- Configuration ---
# 1. SPARQL Endpoints (primary + fallback)
# Primary: Official Nomisma.org SPARQL endpoint
# Fallback: Legacy Nomisma query path (if primary has issues)
SPARQL_ENDPOINTS = [
    "https://nomisma.org/sparql",
    "http://nomisma.org/query",
    "https://www.numismatics.org/sparql",
]
# 2. Default Coordinates for Basic Example (Small region in Greece: Athens/Attica area)
DEFAULT_COORDINATES = {
    "lat_min": 37.5,
    "lat_max": 38.5,
    "lon_min": 23.0,
    "lon_max": 24.5
}

# Optional: Preset BBOXes for areas rich in numismatic finds
PRESET_BBOXES = {
    "Global (All)": {"lat_min": -90.0, "lat_max": 90.0, "lon_min": -180.0, "lon_max": 180.0},
    "Athens (Attica)": {"lat_min": 37.5, "lat_max": 38.5, "lon_min": 23.0, "lon_max": 24.5},
    "Rome (Lazio)": {"lat_min": 41.7, "lat_max": 42.0, "lon_min": 12.3, "lon_max": 12.7},
    "SE England (UK)": {"lat_min": 50.5, "lat_max": 52.5, "lon_min": -1.0, "lon_max": 1.5},
    "Western Anatolia (TR)": {"lat_min": 37.0, "lat_max": 39.5, "lon_min": 26.0, "lon_max": 29.5},
    "Wider Europe Sample": {"lat_min": 40.0, "lat_max": 55.0, "lon_min": -5.0, "lon_max": 20.0},
}

# Sample SPARQL query presets (executed directly, independent of BBOX)
SAMPLE_QUERIES = {
    "List all Roman Emperors": """
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX dcterms: <http://purl.org/dc/terms/>
PREFIX foaf: <http://xmlns.com/foaf/0.1/>
PREFIX nm: <http://nomisma.org/id/>
PREFIX nmo: <http://nomisma.org/ontology#>
PREFIX org: <http://www.w3.org/ns/org#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>

SELECT ?uri ?label WHERE {
  ?uri a foaf:Person ;
       skos:prefLabel ?label ;
       org:hasMembership ?membership .
  ?membership org:role nm:roman_emperor .
  FILTER(langMatches(lang(?label), "EN"))
}
""",
    "All weights of Augustan denarii": """
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX dcterms: <http://purl.org/dc/terms/>
PREFIX nm: <http://nomisma.org/id/>
PREFIX nmo: <http://nomisma.org/ontology#>

SELECT ?type ?weight WHERE {
  ?type nmo:hasAuthority nm:augustus ;
        nmo:hasDenomination nm:denarius ;
        dcterms:source nm:ric .
  ?coin nmo:hasTypeSeriesItem ?type .
  ?coin nmo:hasWeight ?weight
}
""",
    "Coins of RIC Augustus 1A and 1B (with images)": """
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX dcterms: <http://purl.org/dc/terms/>
PREFIX nm: <http://nomisma.org/id/>
PREFIX nmo: <http://nomisma.org/ontology#>
PREFIX foaf: <http://xmlns.com/foaf/0.1/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>

SELECT ?object ?type ?diameter ?weight ?axis ?collection ?obvThumb ?revThumb ?obvRef ?revRef ?comThumb ?comRef WHERE {
  { ?object nmo:hasTypeSeriesItem <http://numismatics.org/ocre/id/ric.1(2).aug.1A> }
  UNION { ?object nmo:hasTypeSeriesItem <http://numismatics.org/ocre/id/ric.1(2).aug.1B> }
  ?object rdf:type nmo:NumismaticObject .
  OPTIONAL { ?object nmo:hasWeight ?weight }
  OPTIONAL { ?object nmo:hasDiameter ?diameter }
  OPTIONAL { ?object nmo:hasAxis ?axis }
  OPTIONAL { ?object nmo:hasCollection ?colUri .
            ?colUri skos:prefLabel ?collection FILTER(langMatches(lang(?collection), "EN")) }
  OPTIONAL { ?object foaf:thumbnail ?comThumb }
  OPTIONAL { ?object foaf:depiction ?comRef }
  OPTIONAL { ?object nmo:hasObverse ?obverse . ?obverse foaf:thumbnail ?obvThumb }
  OPTIONAL { ?object nmo:hasObverse ?obverse . ?obverse foaf:depiction ?obvRef }
  OPTIONAL { ?object nmo:hasReverse ?reverse . ?reverse foaf:thumbnail ?revThumb }
  OPTIONAL { ?object nmo:hasReverse ?reverse . ?reverse foaf:depiction ?revRef }
}
LIMIT 200
""",
    "All findspots for RIC Augustus 1A": """
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX dcmitype: <http://purl.org/dc/dcmitype/>
PREFIX dcterms: <http://purl.org/dc/terms/>
PREFIX nm: <http://nomisma.org/id/>
PREFIX nmo: <http://nomisma.org/ontology#>
PREFIX geo: <http://www.w3.org/2003/01/geo/wgs84_pos#>
PREFIX foaf: <http://xmlns.com/foaf/0.1/>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX crm: <http://www.cidoc-crm.org/cidoc-crm/>

SELECT ?object ?title ?findspot ?placeName ?hoard ?hoardLabel ?lat ?long ?type ?burial WHERE {
  { ?object a nmo:NumismaticObject ; nmo:hasTypeSeriesItem <http://numismatics.org/ocre/id/ric.1(2).aug.1A> }
  UNION {
    ?broader skos:broader+ <http://numismatics.org/ocre/id/ric.1(2).aug.1A> .
    ?object nmo:hasTypeSeriesItem ?broader ; a nmo:NumismaticObject
  }
  UNION {
    ?contents a dcmitype:Collection ; nmo:hasTypeSeriesItem <http://numismatics.org/ocre/id/ric.1(2).aug.1A> .
    ?object dcterms:tableOfContents ?contents
  }
  ?object dcterms:title|skos:prefLabel ?title .
  { ?object nmo:hasFindspot/crm:P7_took_place_at/crm:P89_falls_within ?findspot }
  UNION { ?object dcterms:isPartOf ?hoard .
          ?hoard a nmo:Hoard ; skos:prefLabel ?hoardLabel ;
                nmo:hasFindspot/crm:P7_took_place_at/crm:P89_falls_within ?findspot .
          OPTIONAL { ?hoard nmo:hasClosingDate ?burial . FILTER isLiteral(?burial) }
          OPTIONAL { ?hoard nmo:hasClosingDate ?closing . ?closing nmo:hasEndDate ?burial }
  }
  ?findspot rdfs:label ?placeName ; geo:location ?loc .
  ?loc geo:lat ?lat ; geo:long ?long .
  OPTIONAL { ?object rdf:type ?type FILTER (?type != skos:Concept) }
  OPTIONAL { ?object nmo:hasClosingDate ?burial . FILTER isLiteral(?burial) }
}
LIMIT 200
""",
    "All coins found in Northamptonshire": """
PREFIX crm: <http://www.cidoc-crm.org/cidoc-crm/>
PREFIX dcmitype: <http://purl.org/dc/dcmitype/>
PREFIX dcterms: <http://purl.org/dc/terms/>
PREFIX foaf: <http://xmlns.com/foaf/0.1/>
PREFIX geo: <http://www.w3.org/2003/01/geo/wgs84_pos#>
PREFIX nm: <http://nomisma.org/id/>
PREFIX nmo: <http://nomisma.org/ontology#>
PREFIX org: <http://www.w3.org/ns/org#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

SELECT ?coin ?type ?date ?place WHERE {
  ?coin nmo:hasFindspot/crm:P7_took_place_at/crm:P89_falls_within ?place ;
        nmo:hasTypeSeriesItem ?type ; a nmo:NumismaticObject .
  ?place crm:P89_falls_within+ <http://www.wikidata.org/entity/Q23115> .
  ?type nmo:hasEndDate ?date .
}
ORDER BY ASC(?date)
LIMIT 100
""",
}

# 3. SPARQL Query
MAX_LIMIT = 2000
def build_sparql_query(lat_min, lat_max, lon_min, lon_max, mode="Mints", limit=None, offset=None):
    """
    Constructs a SPARQL query to find coin records within a geographical bounding box.
    It retrieves the coin's denomination, mint, issuing authority, and obverse image URL.
    """
    # Use Nomisma ontology (nmo) and more common relations
    if mode == "Findspots":
        query = f"""
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
        PREFIX nmo: <http://nomisma.org/ontology#>
        PREFIX geo: <http://www.w3.org/2003/01/geo/wgs84_pos#>
        PREFIX foaf: <http://xmlns.com/foaf/0.1/>

        SELECT DISTINCT ?findspot ?findspotName ?coinType ?denominationLabel ?authorityLabel ?mintLabel ?imageURL
        WHERE {{
            ?findspot geo:lat ?lat ; geo:long ?long .
            FILTER (?lat >= {lat_min} && ?lat <= {lat_max} && ?long >= {lon_min} && ?long <= {lon_max})

            OPTIONAL {{ ?find rdfs:seeAlso ?findspot . }}
            OPTIONAL {{ ?find nmo:hasFindspot ?findspot . }}
            OPTIONAL {{ ?find nmo:hasTypeSeriesItem ?coinType . }}
            OPTIONAL {{ ?coinType nmo:hasMint ?mint . ?mint skos:prefLabel ?mintLabel . FILTER(lang(?mintLabel) = "en") }}
            OPTIONAL {{ ?coinType nmo:hasAuthority ?authority . ?authority skos:prefLabel ?authorityLabel . FILTER(lang(?authorityLabel) = "en") }}
            OPTIONAL {{ ?coinType nmo:hasDenomination ?denomination . ?denomination skos:prefLabel ?denominationLabel . FILTER(lang(?denominationLabel) = "en") }}
            OPTIONAL {{ ?coinType foaf:depiction ?imageURL . }}
            OPTIONAL {{ ?findspot rdfs:label ?findspotName . }}
        }}
        ORDER BY ?findspotName ?coinType
        LIMIT {limit if limit is not None else MAX_LIMIT}
        {f"OFFSET {offset}" if offset is not None else ""}
        """
    else:
        # Mints within BBOX, plus related coin types and optional depictions
        query = f"""
        PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
        PREFIX nmo: <http://nomisma.org/ontology#>
        PREFIX geo: <http://www.w3.org/2003/01/geo/wgs84_pos#>
        PREFIX foaf: <http://xmlns.com/foaf/0.1/>

        SELECT DISTINCT ?mint ?mintLabel ?coinType ?imageURL ?lat ?long
        WHERE {{
            ?mint rdf:type nmo:Mint ; geo:lat ?lat ; geo:long ?long .
            FILTER (?lat >= {lat_min} && ?lat <= {lat_max} && ?long >= {lon_min} && ?long <= {lon_max})
            OPTIONAL {{ ?mint skos:prefLabel ?mintLabel . FILTER(lang(?mintLabel) = "en") }}
            OPTIONAL {{ ?coinType nmo:hasMint ?mint . }}
            OPTIONAL {{ ?coinType foaf:depiction ?imageURL . }}
        }}
        ORDER BY ?mintLabel ?coinType
        LIMIT {limit if limit is not None else MAX_LIMIT}
        {f"OFFSET {offset}" if offset is not None else ""}
        """
    return query

# 4. Data Fetching Function
@st.cache_data(ttl=3600)
def fetch_coin_data(lat_min, lat_max, lon_min, lon_max, mode="Mints"):
    """
    Executes the SPARQL query and returns results as a Pandas DataFrame.
    """
    st.info("Querying numismatic data... this may take a moment.")
    last_error = None
    attempts = []
    results = None
    raw_preview = None
    last_success_method = None
    last_success_endpoint = None

    # We'll paginate: first page only for UI responsiveness; can extend later
    query = build_sparql_query(lat_min, lat_max, lon_min, lon_max, mode, limit=MAX_LIMIT, offset=0)

    for endpoint in SPARQL_ENDPOINTS:
        # Try POST first, then fallback to GET on 403/405
        for method in ("POST", "GET"):
            sparql = SPARQLWrapper(endpoint)
            sparql.setQuery(query)
            sparql.setReturnFormat(JSON)
            if method == "POST":
                sparql.setMethod(POST)
            try:
                sparql.setTimeout(30)
            except Exception:
                pass
            try:
                sparql.setHTTPHeaders({
                    "User-Agent": "NumismaticExplorer/1.0 (+https://nomisma.org/)",
                    "Accept": "application/sparql-results+json"
                })
            except Exception:
                pass

            try:
                res = sparql.query().convert()
                attempts.append((endpoint, method, "OK"))
                # Capture raw preview safely
                if isinstance(res, (bytes, bytearray)):
                    raw_preview = res.decode("utf-8", errors="ignore")
                    try:
                        results = json.loads(raw_preview)
                    except Exception as decode_err:
                        last_error = (endpoint, f"Non-JSON response (length {len(res)}). Decode error: {decode_err}")
                        results = None
                        attempts.append((endpoint, method, "Non-JSON"))
                        continue
                else:
                    results = res
                    try:
                        raw_preview = json.dumps(results)[:4000]
                    except Exception:
                        raw_preview = str(results)[:4000]
                last_success_method = method
                last_success_endpoint = endpoint
                break
            except Exception as e:
                err_text = str(e)
                attempts.append((endpoint, method, err_text))
                # If POST returns 403/405, try GET before switching endpoint
                if method == "POST" and ("403" in err_text or "405" in err_text):
                    continue
                last_error = (endpoint, e)
                results = None
                # Move to next endpoint
                break
        if results is not None:
            break

    if results is None:
        endpoint_msg = last_error[0] if last_error else "<unknown>"
        detail_msg = last_error[1] if last_error else "No details"
        attempts_text = "; ".join([f"{ep} via {m}: {t}" for ep, m, t in attempts[-6:]])
        st.error(
            f"Error fetching data: Could not connect to any SPARQL endpoint. "
            f"Last tried: {endpoint_msg}. Details: {detail_msg}. Attempts: {attempts_text}"
        )
        return None, {
            "query": query,
            "attempts": attempts,
            "endpoint": endpoint_msg,
            "method": None,
            "raw_preview": raw_preview,
        }

    # Safely extract bindings
    bindings = []
    try:
        bindings = results.get("results", {}).get("bindings", [])
    except Exception:
        pass

    if not bindings:
        st.warning("Query succeeded but returned no rows or unexpected format.")
        return pd.DataFrame(), {
            "query": query,
            "attempts": attempts,
            "endpoint": last_success_endpoint,
            "method": last_success_method,
            "raw_preview": raw_preview,
        }

    data = []
    for binding in bindings:
        row = {}
        for key, val in binding.items():
            if isinstance(val, dict) and "value" in val:
                row[key] = val["value"]
            else:
                row[key] = val
        data.append(row)
        
    df = pd.DataFrame(data)
    
    # Clean up column names and fill missing values
    df.columns = [col.replace("Label", "") for col in df.columns]
    if "findspotName" in df.columns:
        df = df.rename(columns={"findspotName": "Findspot"})
    if "coinType" in df.columns:
        df = df.rename(columns={"coinType": "Coin Type URI"})
    if "imageURL" in df.columns:
        df = df.rename(columns={"imageURL": "Image URI"})
    # Drop duplicates that may arise from shared coin type definitions
    # Ensure unique column names after transformations to avoid Streamlit/pyarrow errors
    seen_names = {}
    unique_cols = []
    for col in df.columns:
        if col not in seen_names:
            seen_names[col] = 0
            unique_cols.append(col)
        else:
            seen_names[col] += 1
            unique_cols.append(f"{col}_{seen_names[col]}")
    df.columns = unique_cols

    subset_cols = [c for c in ['Image URI', 'Findspot'] if c in df.columns]
    if subset_cols:
        df = df.drop_duplicates(subset=subset_cols, keep='first')
    df = df.fillna('N/A')

    return df, {
        "query": query,
        "attempts": attempts,
        "endpoint": last_success_endpoint,
        "method": last_success_method,
        "raw_preview": raw_preview,
    }

# Cached helper to resolve an image for a given Coin Type URI via JSON-LD
@st.cache_data(ttl=3600)
def resolve_coin_type_image(coin_type_uri: str) -> str:
    if not coin_type_uri:
        return ""
    try:
        headers = {
            "Accept": "application/ld+json, application/json;q=0.9, */*;q=0.1",
            "User-Agent": "NumismaticExplorer/1.0"
        }
        # Some providers support content negotiation; also try explicit .json or .jsonld
        candidate_urls = [
            coin_type_uri,
            f"{coin_type_uri}.json",
            f"{coin_type_uri}.jsonld",
            f"{coin_type_uri}.rdf"
        ]
        for url in candidate_urls:
            try:
                resp = requests.get(url, headers=headers, timeout=10)
                if resp.status_code >= 400:
                    continue
                content_type = resp.headers.get("Content-Type", "").lower()
                data = None
                if "json" in content_type or url.endswith(".json") or url.endswith(".jsonld"):
                    data = resp.json()
                else:
                    # As a fallback, try scraping og:image from HTML
                    html = resp.text
                    # Very simple meta tag extraction without external deps
                    og_marker = 'property="og:image"'
                    idx = html.find(og_marker)
                    if idx != -1:
                        # Find content attribute following this marker
                        content_key = 'content="'
                        cstart = html.find(content_key, idx)
                        if cstart != -1:
                            cstart += len(content_key)
                            cend = html.find('"', cstart)
                            if cend != -1:
                                return html[cstart:cend]
                    # Not JSON/HTML with usable tag
                    continue
                # Search common JSON-LD structures for image properties
                def find_image(obj):
                    if isinstance(obj, dict):
                        # Common keys
                        for key in [
                            "foaf:depiction", "depiction", "thumbnail", "schema:image",
                            "image", "http://xmlns.com/foaf/0.1/depiction", "http://schema.org/image"
                        ]:
                            if key in obj:
                                val = obj[key]
                                if isinstance(val, str):
                                    return val
                                if isinstance(val, dict) and "@id" in val and isinstance(val["@id"], str):
                                    return val["@id"]
                                if isinstance(val, list):
                                    for item in val:
                                        if isinstance(item, str):
                                            return item
                                        if isinstance(item, dict) and "@id" in item and isinstance(item["@id"], str):
                                            return item["@id"]
                        # Also check @graph arrays
                        for v in obj.values():
                            res = find_image(v)
                            if res:
                                return res
                    elif isinstance(obj, list):
                        for el in obj:
                            res = find_image(el)
                            if res:
                                return res
                    return ""
                img = find_image(data)
                if img:
                    return img
            except Exception:
                continue
    except Exception:
        pass
    return ""

# Batch resolve images for multiple coin types via SPARQL foaf:depiction
@st.cache_data(ttl=1800)
def resolve_images_via_sparql(coin_type_uris):
    coin_type_uris = [u for u in coin_type_uris if u]
    if not coin_type_uris:
        return {}
    values = " ".join([f"(<{u}>)" for u in coin_type_uris])
    query = f"""
    PREFIX foaf: <http://xmlns.com/foaf/0.1/>
    SELECT ?coinType ?image WHERE {{
        VALUES (?coinType) {{ {values} }}
        OPTIONAL {{ ?coinType foaf:depiction ?image }}
    }}
    """
    mapping = {}
    for endpoint in SPARQL_ENDPOINTS:
        try:
            sparql = SPARQLWrapper(endpoint)
            sparql.setReturnFormat(JSON)
            sparql.setMethod(POST)
            try:
                sparql.setTimeout(20)
            except Exception:
                pass
            sparql.setQuery(query)
            res = sparql.query().convert()
            if isinstance(res, (bytes, bytearray)):
                res = json.loads(res.decode("utf-8", errors="ignore"))
            bindings = res.get("results", {}).get("bindings", [])
            for b in bindings:
                ct = b.get("coinType", {}).get("value")
                img = b.get("image", {}).get("value")
                if ct and img and ct not in mapping:
                    mapping[ct] = img
            break
        except Exception:
            continue
    return mapping

# Resolve an image URL by scraping og:image from an object/record HTML page
@st.cache_data(ttl=3600)
def resolve_object_image(object_uri: str) -> str:
    if not object_uri:
        return ""
    try:
        headers = {
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "User-Agent": "NumismaticExplorer/1.0"
        }
        resp = requests.get(object_uri, headers=headers, timeout=10)
        if resp.status_code >= 400:
            return ""
        html = resp.text
        # Very simple extraction of og:image meta
        marker = 'property="og:image"'
        i = html.find(marker)
        if i != -1:
            content_key = 'content="'
            cstart = html.find(content_key, i)
            if cstart != -1:
                cstart += len(content_key)
                cend = html.find('"', cstart)
                if cend != -1:
                    return html[cstart:cend]
    except Exception:
        pass
    return ""

# 5. App Layout and Logic
def main():
    st.set_page_config(layout="wide", page_title="Numismatic Coin Explorer")
    st.title("🪙 Numismatic Coin Distribution Explorer")
    st.markdown("Use the coordinates to define a region and find associated coins from the Nomisma LOD ecosystem.")

    st.sidebar.header("Geographical Region (BBOX)")

    # Region presets to help users pick areas likely to return results
    preset_name = st.sidebar.selectbox("Preset Region (optional)", ["Custom"] + list(PRESET_BBOXES.keys()), index=1)
    if preset_name != "Custom":
        preset_coords = PRESET_BBOXES[preset_name]
    else:
        preset_coords = DEFAULT_COORDINATES

    # Query mode selector
    mode = st.sidebar.selectbox("Query Mode", ["Mints", "Findspots"], index=0)
    manual_sample = st.sidebar.selectbox("Sample Queries (optional)", ["None"] + list(SAMPLE_QUERIES.keys()), index=0)
    is_sample = manual_sample != "None"

    # User input for coordinates and pagination
    with st.sidebar.form("coords_form"):
        lat_min = st.number_input("Min Latitude (South)", value=preset_coords["lat_min"], format="%.3f")
        lat_max = st.number_input("Max Latitude (North)", value=preset_coords["lat_max"], format="%.3f")
        lon_min = st.number_input("Min Longitude (West)", value=preset_coords["lon_min"], format="%.3f")
        lon_max = st.number_input("Max Longitude (East)", value=preset_coords["lon_max"], format="%.3f")
        page_size = st.number_input("Page size", min_value=10, max_value=1000, value=200, step=10)
        page_index = st.number_input("Page index (0-based)", min_value=0, value=0, step=1)
        submitted = st.form_submit_button("Search for Coins")

    if submitted:
        # Basic validation
        if lat_min >= lat_max or lon_min >= lon_max:
            st.error("Invalid coordinates: Max must be greater than Min for both Latitude and Longitude.")
            return

        st.subheader(f"Results for Region: ({lat_min}° to {lat_max}° N, {lon_min}° to {lon_max}° E)")
        
        # Fetch the data
        # If a sample query is selected, run it directly; else build BBOX query with pagination
        if manual_sample != "None":
            paged_query = SAMPLE_QUERIES[manual_sample]
        else:
            paged_query = build_sparql_query(lat_min, lat_max, lon_min, lon_max, mode, limit=int(page_size), offset=int(page_index) * int(page_size))
        # Temporarily call fetch and then override its query by reusing its machinery for execution
        # Simpler: execute directly here to honor pagination
        def run_query(query_str):
            last_error = None
            attempts = []
            results = None
            raw_preview = None
            last_success_method = None
            last_success_endpoint = None
            for endpoint in SPARQL_ENDPOINTS:
                for method in ("POST", "GET"):
                    sparql = SPARQLWrapper(endpoint)
                    sparql.setQuery(query_str)
                    sparql.setReturnFormat(JSON)
                    if method == "POST":
                        sparql.setMethod(POST)
                    try:
                        sparql.setTimeout(30)
                    except Exception:
                        pass
                    try:
                        sparql.setHTTPHeaders({
                            "User-Agent": "NumismaticExplorer/1.0 (+https://nomisma.org/)",
                            "Accept": "application/sparql-results+json"
                        })
                    except Exception:
                        pass
                    try:
                        res = sparql.query().convert()
                        attempts.append((endpoint, method, "OK"))
                        if isinstance(res, (bytes, bytearray)):
                            raw_preview = res.decode("utf-8", errors="ignore")
                            results = json.loads(raw_preview)
                        else:
                            results = res
                            raw_preview = json.dumps(results)[:4000]
                        last_success_method = method
                        last_success_endpoint = endpoint
                        break
                    except Exception as e:
                        attempts.append((endpoint, method, str(e)))
                        if method == "POST" and ("403" in str(e) or "405" in str(e)):
                            continue
                        last_error = (endpoint, e)
                        results = None
                        break
                if results is not None:
                    break
            return results, attempts, last_success_endpoint, last_success_method, raw_preview, last_error

        results, attempts, last_success_endpoint, last_success_method, raw_preview, last_error = run_query(paged_query)
        if results is None:
            st.error("Query failed. See Debug section below.")
            df, debug = pd.DataFrame(), {"query": paged_query, "attempts": attempts, "endpoint": last_success_endpoint, "method": last_success_method, "raw_preview": raw_preview}
        else:
            bindings = results.get("results", {}).get("bindings", [])
            rows = []
            for b in bindings:
                r = {}
                for k, v in b.items():
                    r[k] = v.get("value") if isinstance(v, dict) else v
                rows.append(r)
            df = pd.DataFrame(rows)
            df.columns = [c.replace("Label", "") for c in df.columns]
            if "coinType" in df.columns:
                df = df.rename(columns={"coinType": "Coin Type URI"})
            if "imageURL" in df.columns:
                df = df.rename(columns={"imageURL": "Image URI"})
            # Ensure unique columns
            seen = {}
            uniq = []
            for c in df.columns:
                if c in seen:
                    seen[c] += 1
                    uniq.append(f"{c}_{seen[c]}")
                else:
                    seen[c] = 0
                    uniq.append(c)
            df.columns = uniq
            df = df.fillna('N/A')
            debug = {"query": paged_query, "attempts": attempts, "endpoint": last_success_endpoint, "method": last_success_method, "raw_preview": raw_preview}
        # df and debug are already set from the paginated run
        
        if df is not None and not df.empty:
            if is_sample:
                st.success(f"Found **{len(df)}** records for sample query: {manual_sample}.")
            else:
                st.success(f"Found **{len(df)}** unique {mode.lower()} records in this region.")

            # --- Data Visualization and Image Display ---
            
            # 1. Display the raw data
            st.markdown("### Raw Data (Metadata and Image URIs)")
            st.dataframe(df, height=300, use_container_width=True)

            # 2. Display coin types with images
            st.markdown("### Coin Visuals and Details (Showing First 25)")
            
            # Prepare columns for clean display
            if is_sample:
                # Generic display for sample queries: try to include common fields
                image_candidates = ["Image URI", "obvRef", "revRef", "comRef", "obvThumb", "revThumb", "comThumb"]
                meta_candidates = ["object", "type", "collection", "weight", "diameter", "axis", "mint", "Findspot"]
                available_images = [c for c in image_candidates if c in df.columns]
                available_meta = [c for c in meta_candidates if c in df.columns]
                base_cols = available_images + available_meta
                display_df = df[base_cols].copy() if base_cols else df.copy()
            elif mode == "Mints":
                tmp_df = df.rename(columns={"mintLabel": "mint"})
                desired_cols = ["Image URI", "mint", "Coin Type URI", "lat", "long"]
                display_df = tmp_df[[c for c in desired_cols if c in tmp_df.columns]].copy()
                # If no Image URI, prefill from SPARQL depiction where possible
                if "Image URI" not in display_df.columns and "Coin Type URI" in display_df.columns:
                    mapping = resolve_images_via_sparql(display_df["Coin Type URI"].tolist())
                    if mapping:
                        display_df["Image URI"] = display_df["Coin Type URI"].map(mapping).fillna('N/A')
            else:
                desired_cols = ["Image URI", "Findspot", "denomination", "authority", "mint"]
                display_df = df[[c for c in desired_cols if c in df.columns]].copy()
            
            # Iterate and display results
            for index, row in display_df.head(25).iterrows(): # Limit to first 25 for performance
                col1, col2 = st.columns([1, 4])
                
                # Column 1: Image - only if present
                image_url = row.get('Image URI', 'N/A') if isinstance(row, dict) else (row['Image URI'] if 'Image URI' in row else 'N/A')
                # Fallback order: explicit image bindings from sample queries, then resolve by coin type
                if (not image_url or image_url == 'N/A'):
                    for cand in ['obvRef', 'revRef', 'comRef', 'obvThumb', 'revThumb', 'comThumb']:
                        val = row.get(cand) if isinstance(row, dict) else (row[cand] if cand in row else None)
                        if val and val != 'N/A':
                            image_url = val
                            break
                if (not image_url or image_url == 'N/A'):
                    # Try resolving from object URI (sample queries often return ?object)
                    object_uri = row.get('object') if isinstance(row, dict) else (row['object'] if 'object' in row else None)
                    if object_uri:
                        resolved_obj = resolve_object_image(object_uri)
                        if resolved_obj:
                            image_url = resolved_obj
                if (not image_url or image_url == 'N/A'):
                    # Finally, try resolving from coin type page
                    coin_type_fallback = row.get('Coin Type URI') if isinstance(row, dict) else (row['Coin Type URI'] if 'Coin Type URI' in row else None)
                    if coin_type_fallback:
                        resolved = resolve_coin_type_image(coin_type_fallback)
                        if resolved:
                            image_url = resolved
                if image_url and image_url != 'N/A':
                    col1.image(image_url, caption="Coin Image", use_column_width="auto")
                else:
                    col1.info("No image available")

                # Column 2: Metadata
                if is_sample:
                    # Show a compact set of fields if present
                    sample_fields = [
                        ("Object", 'object'),
                        ("Type", 'type'),
                        ("Collection", 'collection'),
                        ("Weight", 'weight'),
                        ("Diameter", 'diameter'),
                        ("Axis", 'axis'),
                        ("Mint", 'mint'),
                        ("Findspot", 'Findspot'),
                    ]
                    for label, key in sample_fields:
                        val = row.get(key) if isinstance(row, dict) else (row[key] if key in row else None)
                        if val is not None:
                            col2.markdown(f"**{label}:** {val}")
                elif mode == "Mints":
                    mint_label = row.get('mint', 'N/A') if isinstance(row, dict) else (row['mint'] if 'mint' in row else 'N/A')
                    coin_type = row.get('Coin Type URI', 'N/A') if isinstance(row, dict) else (row['Coin Type URI'] if 'Coin Type URI' in row else 'N/A')
                    lat = row.get('lat', 'N/A') if isinstance(row, dict) else (row['lat'] if 'lat' in row else 'N/A')
                    lon = row.get('long', 'N/A') if isinstance(row, dict) else (row['long'] if 'long' in row else 'N/A')
                    col2.markdown(f"**Mint:** {mint_label}")
                    col2.markdown(f"**Coin Type URI:** {coin_type}")
                    col2.markdown(f"**Location:** {lat}, {lon}")
                else:
                    findspot = row.get('Findspot', 'N/A') if isinstance(row, dict) else (row['Findspot'] if 'Findspot' in row else 'N/A')
                    denomination = row.get('denomination', 'N/A') if isinstance(row, dict) else (row['denomination'] if 'denomination' in row else 'N/A')
                    authority = row.get('authority', 'N/A') if isinstance(row, dict) else (row['authority'] if 'authority' in row else 'N/A')
                    mint = row.get('mint', 'N/A') if isinstance(row, dict) else (row['mint'] if 'mint' in row else 'N/A')
                    col2.markdown(f"**Findspot:** {findspot}")
                    col2.markdown(f"**Denomination:** {denomination}")
                    col2.markdown(f"**Authority:** {authority}")
                    col2.markdown(f"**Mint:** {mint}")
                if image_url and image_url != 'N/A':
                    col2.markdown(f"**Image Source:** [Link to Image]({image_url})")

                st.markdown("---")
            
            # --- Next Steps for ML/Embeddings ---
            st.markdown("---")
            st.markdown("### 💡 Project Next Steps")
            st.markdown(
                """
                The **`Image URI`** column contains the links you need for your image averaging project.
                
                1.  **Iterate and Download:** Write a separate script that iterates through the `Image URI` column of the full DataFrame and uses the `requests` library to download the images locally for your machine learning process.
                2.  **Generate Embeddings:** Feed the downloaded images into a pre-trained CNN (e.g., ResNet) to generate **image embeddings** (vectors).
                3.  **Calculate Average:** Compute the **geometric median** (or mean) of the resulting vectors to get your "average collected coin" embedding for the region.
                """
            )
        
        elif df is not None and df.empty:
             st.warning("No coins found within the specified bounding box. Try expanding the coordinates or adjusting the time range (not implemented in this basic query).")
        
        # Debug information expander
        if debug is not None:
            with st.expander("🧠 Debug: SPARQL Request/Response Details"):
                st.markdown("**Endpoint:** " + str(debug.get("endpoint")))
                st.markdown("**Method:** " + str(debug.get("method")))
                st.markdown("**Attempts:**")
                st.json(debug.get("attempts"))
                st.markdown("**SPARQL Query:**")
                st.code(debug.get("query") or "", language="sparql")
                st.markdown("**Raw Response Preview (truncated):**")
                st.code(debug.get("raw_preview") or "(no preview)")

                    
if __name__ == "__main__":
    main()
