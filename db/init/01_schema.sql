-- ============================================================
-- Olist schema: parents first, then dependent tables
-- ============================================================

-- ---------- Independent tables ----------

CREATE TABLE customers (
    customer_id              VARCHAR(32)  PRIMARY KEY,
    customer_unique_id       VARCHAR(32)  NOT NULL,
    customer_zip_code_prefix VARCHAR(5)   NOT NULL,
    customer_city            VARCHAR(100) NOT NULL,
    customer_state           CHAR(2)      NOT NULL
);

CREATE TABLE sellers (
    seller_id              VARCHAR(32)  PRIMARY KEY,
    seller_zip_code_prefix VARCHAR(5)   NOT NULL,
    seller_city            VARCHAR(100) NOT NULL,
    seller_state           CHAR(2)      NOT NULL
);

CREATE TABLE category_translation (
    product_category_name         VARCHAR(100) PRIMARY KEY,
    product_category_name_english VARCHAR(100) NOT NULL
);

CREATE TABLE geolocation (
    zip_code_prefix VARCHAR(5)       PRIMARY KEY,
    latitude        DOUBLE PRECISION NOT NULL,
    longitude       DOUBLE PRECISION NOT NULL,
    city            VARCHAR(100)     NOT NULL,
    state           CHAR(2)          NOT NULL
);

-- ---------- Products ----------

CREATE TABLE products (
    product_id                 VARCHAR(32)  PRIMARY KEY,
    product_category_name      VARCHAR(100) REFERENCES category_translation (product_category_name),
    product_name_length        INTEGER CHECK (product_name_length >= 0),
    product_description_length INTEGER CHECK (product_description_length >= 0),
    product_photos_qty         INTEGER CHECK (product_photos_qty >= 0),
    product_weight_g           INTEGER CHECK (product_weight_g >= 0),
    product_length_cm          INTEGER CHECK (product_length_cm >= 0),
    product_height_cm          INTEGER CHECK (product_height_cm >= 0),
    product_width_cm           INTEGER CHECK (product_width_cm >= 0)
);

-- ---------- Orders ----------

CREATE TABLE orders (
    order_id                      VARCHAR(32) PRIMARY KEY,
    customer_id                   VARCHAR(32) NOT NULL REFERENCES customers (customer_id),
    order_status                  VARCHAR(20) NOT NULL CHECK (order_status IN (
                                      'created', 'approved', 'invoiced', 'processing',
                                      'shipped', 'delivered', 'canceled', 'unavailable')),
    order_purchase_timestamp      TIMESTAMP   NOT NULL,
    order_approved_at             TIMESTAMP,
    order_delivered_carrier_date  TIMESTAMP,
    order_delivered_customer_date TIMESTAMP,
    order_estimated_delivery_date DATE        NOT NULL
);

-- ---------- Order children ----------

CREATE TABLE order_items (
    order_id            VARCHAR(32)   NOT NULL REFERENCES orders (order_id),
    order_item_id       SMALLINT      NOT NULL,
    product_id          VARCHAR(32)   NOT NULL REFERENCES products (product_id),
    seller_id           VARCHAR(32)   NOT NULL REFERENCES sellers (seller_id),
    shipping_limit_date TIMESTAMP     NOT NULL,
    price               NUMERIC(10,2) NOT NULL CHECK (price > 0),
    freight_value       NUMERIC(10,2) NOT NULL CHECK (freight_value >= 0),
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE payments (
    order_id             VARCHAR(32)   NOT NULL REFERENCES orders (order_id),
    payment_sequential   SMALLINT      NOT NULL,
    payment_type         VARCHAR(20)   NOT NULL,
    payment_installments SMALLINT      NOT NULL CHECK (payment_installments >= 0),
    payment_value        NUMERIC(10,2) NOT NULL CHECK (payment_value >= 0),
    PRIMARY KEY (order_id, payment_sequential)
);

CREATE TABLE reviews (
    review_id               VARCHAR(32) NOT NULL,
    order_id                VARCHAR(32) NOT NULL REFERENCES orders (order_id),
    review_score            SMALLINT    NOT NULL CHECK (review_score BETWEEN 1 AND 5),
    review_comment_title    TEXT,
    review_comment_message  TEXT,
    review_creation_date    DATE        NOT NULL,
    review_answer_timestamp TIMESTAMP   NOT NULL,
    PRIMARY KEY (review_id, order_id)
);

-- ---------- Indexes (FK columns + common filters) ----------

CREATE INDEX idx_customers_unique_id      ON customers   (customer_unique_id);
CREATE INDEX idx_orders_customer_id       ON orders      (customer_id);
CREATE INDEX idx_orders_purchase_ts       ON orders      (order_purchase_timestamp);
CREATE INDEX idx_order_items_product_id   ON order_items (product_id);
CREATE INDEX idx_order_items_seller_id    ON order_items (seller_id);
CREATE INDEX idx_reviews_order_id         ON reviews     (order_id);
CREATE INDEX idx_products_category        ON products    (product_category_name);

-- ---------- Table descriptions ----------

COMMENT ON TABLE customers            IS 'One row per order-customer link. customer_unique_id identifies the real person.';
COMMENT ON TABLE sellers              IS 'Marketplace sellers.';
COMMENT ON TABLE category_translation IS 'Portuguese to English product category names.';
COMMENT ON TABLE geolocation          IS 'One row per zip prefix (deduplicated, averaged lat/lng). No FKs point here; use LEFT JOIN.';
COMMENT ON TABLE products             IS 'Product catalogue. Category may be NULL (unknown).';
COMMENT ON TABLE orders               IS 'One row per order. Delivery dates are NULL for undelivered orders.';
COMMENT ON TABLE order_items          IS 'One row per item in an order. price = item revenue; freight_value = shipping.';
COMMENT ON TABLE payments             IS 'One row per payment method used for an order. payment_value includes freight and interest.';
COMMENT ON TABLE reviews              IS 'Customer reviews. An order can have more than one review.';