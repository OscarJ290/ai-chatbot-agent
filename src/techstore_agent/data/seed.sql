-- Synthetic orders. Every customer name is fictional.
INSERT OR IGNORE INTO orders
    (order_id, customer_name, item, quantity, total_mxn, status, ordered_on, estimated_delivery, delivered_on)
VALUES
    ('TS10234', 'John Sample', 'Audífonos inalámbricos Demo X1', 1, 899.00, 'delivered', '2026-11-09', '2026-11-16', '2026-11-13'),
    ('TS10235', 'Ana Prueba', 'Teclado mecánico Demo K2', 1, 1299.00, 'delivered', '2026-11-12', '2026-11-19', '2026-11-18'),
    ('TS10236', 'Carlos Ejemplo', 'Monitor Demo 24 pulgadas', 1, 3499.00, 'shipped', '2026-11-24', '2026-12-01', NULL),
    ('TS10237', 'María Ficticia', 'Mouse Demo M3', 2, 598.00, 'processing', '2026-11-20', '2026-11-27', NULL),
    ('TS10238', 'Ana Prueba', 'Base para laptop Demo S1', 1, 459.00, 'shipped', '2026-11-25', '2026-12-02', NULL),
    ('TS10239', 'Luis Simulado', 'Cámara web Demo C5', 1, 749.00, 'cancelled', '2026-11-02', NULL, NULL);
