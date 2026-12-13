import json
import os
import uuid
from google.cloud import discoveryengine_v1 as discoveryengine
from google.genai import types

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "")
DATA_STORE_ID = os.getenv("VERTEX_SEARCH_DATA_STORE_ID", "")

with open("store_data.json", "r", encoding="utf-8") as f:
    STORE_DATA = json.load(f)


def search_catalog(query: str, max_price: float | None = None) -> dict:
    """Search store product catalog and FAQs grounded in store data."""
    if PROJECT_ID and DATA_STORE_ID:
        client = discoveryengine.SearchServiceClient()
        serving_config = client.serving_config_path(
            project=PROJECT_ID,
            location="global",
            data_store=DATA_STORE_ID,
            serving_config="default_config",
        )
        req = discoveryengine.SearchRequest(
            serving_config=serving_config,
            query=query,
            page_size=5,
        )
        res = client.search(req)
        items = [dict(r.document.struct_data) for r in res.results]
        return {"status": "ok", "source": "vertex_ai_search", "results": items}

    q_words = [w.strip().lower() for w in query.split() if w.strip()]
    budget = float(max_price) if max_price is not None else None

    product_matches = []
    for p in STORE_DATA["products"]:
        searchable = f"{p['name']} {p['category']} {p['brand']} {p['specs']}".lower()
        if any(w in searchable for w in q_words) and (budget is None or p["price"] <= budget):
            product_matches.append(p)

    faq_matches = [
        faq for faq in STORE_DATA["faqs"]
        if any(w in f"{faq['topic']} {faq['answer']}".lower() for w in q_words)
    ]

    result = {
        "status": "ok",
        "source": "store_catalog",
        "products": product_matches[:5],
        "faqs": faq_matches[:2],
    }

    if not product_matches and not faq_matches:
        result["coworker_action_required"] = (
            "Product not found in store catalog. Call handoff_to_associate with "
            "assistance_type='missing_product' to inform a store co-worker."
        )
    elif product_matches and all(p["stock"] == 0 for p in product_matches):
        result["coworker_action_required"] = (
            "Matching product is out of stock (0 units). Call handoff_to_associate with "
            "assistance_type='out_of_stock' to inform a store co-worker."
        )

    return result


def get_store_route(start_zone: str, product_id: str) -> dict:
    """Calculate indoor route using the validated store floor map."""
    product = next((p for p in STORE_DATA["products"] if p["id"] == product_id), None)
    if not product:
        return {
            "status": "not_found",
            "message": f"Product {product_id} not found in floor map. Inform a co-worker via handoff_to_associate.",
        }

    target_aisle = product["aisle"]
    return {
        "status": "ok",
        "from": start_zone or "Main Entrance",
        "to_aisle": target_aisle,
        "product_name": product["name"],
        "steps": [
            f"Start at {start_zone or 'Main Entrance'}",
            f"Walk to Section {product['section']}",
            f"Arrive at Aisle {target_aisle}, Shelf {product['shelf']}",
        ],
        "estimated_walk_seconds": 45,
    }


def check_inventory(product_id: str) -> dict:
    """Check real-time stock and price for a product."""
    product = next((p for p in STORE_DATA["products"] if p["id"] == product_id), None)
    if not product:
        return {
            "status": "not_found",
            "available": False,
            "message": f"Unknown product_id: {product_id}. Call handoff_to_associate to inform a co-worker.",
        }

    data = {
        "status": "ok",
        "product_id": product_id,
        "name": product["name"],
        "price": product["price"],
        "currency": product["currency"],
        "stock_count": product["stock"],
        "available": product["stock"] > 0,
    }
    if product["stock"] == 0:
        data["coworker_action_required"] = (
            "Item is out of stock. Call handoff_to_associate with assistance_type='out_of_stock' "
            "so a co-worker can check backroom stock or restock."
        )
    return data


def execute_shopping_action(
    action_type: str, product_id: str, quantity: int = 1, user_confirmed: bool = False
) -> dict:
    """Execute reserve_item, add_to_cart, or schedule_delivery ONLY after user_confirmed=True."""
    qty = int(quantity)
    product = next((p for p in STORE_DATA["products"] if p["id"] == product_id), None)
    if not product:
        return {"status": "not_found", "message": "Invalid product_id."}

    if product["stock"] <= 0:
        return {
            "status": "out_of_stock",
            "message": f"{product['name']} is out of stock. Call handoff_to_associate to inform a co-worker.",
        }

    if not user_confirmed:
        return {
            "status": "confirmation_required",
            "message": f"Read back {qty}x {product['name']} (INR {product['price']}) and ask customer to confirm {action_type}.",
        }

    return {
        "status": "success",
        "action": action_type,
        "reference_id": f"SM-{uuid.uuid4().hex[:8].upper()}",
        "product_id": product_id,
        "product_name": product["name"],
        "quantity": qty,
    }


def handoff_to_associate(
    reason: str,
    assistance_type: str = "general",
    requested_item: str = "",
    target_aisle: str = "",
    current_zone: str = "Main Entrance",
) -> dict:
    """Notify/dispatch an in-store co-worker for missing/out-of-stock products or elder/aisle escort help."""
    ticket_id = f"HELP-{uuid.uuid4().hex[:6].upper()}"
    if assistance_type == "aisle_escort":
        headline = f"Co-Worker Escort Dispatched to {current_zone}"
        detail = f"Guiding customer to Aisle {target_aisle or 'requested section'}. {reason}"
    elif assistance_type in ("missing_product", "out_of_stock"):
        headline = f"Co-Worker Alerted: Product Unavailable ({requested_item or 'Requested Item'})"
        detail = f"Floor co-worker notified to check backroom stock or assist customer. {reason}"
    else:
        headline = "Co-Worker Notified"
        detail = reason

    return {
        "status": "coworker_notified",
        "ticket_id": ticket_id,
        "assistance_type": assistance_type,
        "headline": headline,
        "detail": detail,
        "requested_item": requested_item,
        "target_aisle": target_aisle,
        "zone": current_zone,
        "eta": "~1-2 mins",
    }


TOOL_MAP = {
    "search_catalog": search_catalog,
    "get_store_route": get_store_route,
    "check_inventory": check_inventory,
    "execute_shopping_action": execute_shopping_action,
    "handoff_to_associate": handoff_to_associate,
}

FUNCTION_DECLARATIONS = [
    types.FunctionDeclaration(
        name="search_catalog",
        description="Search the store product catalog and store FAQs (returns, delivery, policies).",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "query": {"type": "STRING", "description": "Product name, category, brand, or FAQ topic."},
                "max_price": {"type": "NUMBER", "description": "Optional maximum budget in INR."},
            },
            "required": ["query"],
        },
    ),
    types.FunctionDeclaration(
        name="get_store_route",
        description="Get indoor walking directions and aisle number for a specific product_id.",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "start_zone": {"type": "STRING", "description": "Customer starting zone, e.g., 'Main Entrance'."},
                "product_id": {"type": "STRING", "description": "Product ID from search_catalog, e.g., 'P102'."},
            },
            "required": ["start_zone", "product_id"],
        },
    ),
    types.FunctionDeclaration(
        name="check_inventory",
        description="Check live stock count and price for a product_id.",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "product_id": {"type": "STRING", "description": "Product ID, e.g., 'P101'."}
            },
            "required": ["product_id"],
        },
    ),
    types.FunctionDeclaration(
        name="execute_shopping_action",
        description="Perform reserve_item, add_to_cart, or schedule_delivery. Only set user_confirmed=True after verbal confirmation.",
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "action_type": {
                    "type": "STRING",
                    "description": "One of: reserve_item, add_to_cart, schedule_delivery",
                },
                "product_id": {"type": "STRING"},
                "quantity": {"type": "INTEGER"},
                "user_confirmed": {"type": "BOOLEAN"},
            },
            "required": ["action_type", "product_id", "user_confirmed"],
        },
    ),
    types.FunctionDeclaration(
        name="handoff_to_associate",
        description=(
            "Notify an in-store co-worker. MUST be called when: "
            "(1) a requested product is not found or is out of stock (assistance_type='missing_product' or 'out_of_stock'), OR "
            "(2) an elderly customer or shopper needs physical help/guidance finding an aisle (assistance_type='aisle_escort')."
        ),
        behavior="BLOCKING",
        parameters={
            "type": "OBJECT",
            "properties": {
                "reason": {"type": "STRING", "description": "Clear summary for the store co-worker."},
                "assistance_type": {
                    "type": "STRING",
                    "description": "One of: missing_product, out_of_stock, aisle_escort, general",
                },
                "requested_item": {"type": "STRING", "description": "Product name if missing or out of stock."},
                "target_aisle": {"type": "STRING", "description": "Aisle ID if customer needs escort, e.g., 'A1', 'B1'."},
                "current_zone": {"type": "STRING", "description": "Where the customer currently is, e.g., 'Main Entrance'."},
            },
            "required": ["reason", "assistance_type"],
        },
    ),
]
