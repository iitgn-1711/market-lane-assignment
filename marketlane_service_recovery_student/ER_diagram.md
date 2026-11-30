# Entity relationship diagram

CUSTOMERS (1) ---> (many) ORDERS <--- (1) WAREHOUSES
ORDERS (1) ---> (many) ORDER_ITEMS <--- (1) PRODUCTS
ORDERS (1) ---> (0 or 1) DELIVERIES
ORDERS (1) ---> (0 or many) SUPPORT_TICKETS
ORDERS (1) ---> (0 or 1) CUSTOMER_FEEDBACK
CUSTOMERS (1) ---> (many) APP_SESSIONS
CUSTOMERS (1) ---> (many) SERVICE_OUTREACH

Aggregate order lines before order joins; deduplicate sessions by session_id.
