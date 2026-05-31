# Technical Design Document - Store Intelligence System

This document outlines the detailed system design, database schemas, computer vision spatial coordinate calibrations, and scalability specs for the Purplle AI Store Intelligence System.

---

## 1. System Components & Data Flow

Our system consists of three decoupled layers that run inside a unified Docker environment:

```
+-----------------------------------------------------------------------------------+
|                              DOCKER CONTAINER APP                                 |
|                                                                                   |
|  +---------------------+        +--------------------+        +----------------+  |
|  |     CCTV FEEDS      |        |     POS SALES      |        |  STORE LAYOUT  |  |
|  |   (5x Video Clips)  |        |    (POS CSV)       |        | (Excel Shapes) |  |
|  +----------+----------+        +---------+----------+        +-------+--------+  |
|             |                             |                           |           |
|             v                             |                           |           |
|  +----------+----------+                  |                           |           |
|  |   VIDEO PROCESSOR   |                  |                           |           |
|  | (YOLOv11+ByteTrack) |                  |                           |           |
|  +----------+----------+                  |                           |           |
|             |                             |                           |           |
|             v (Structured Events)         |                           |           |
|  +----------+----------+                  |                           |           |
|  |   SQLITE DATABASE   |<-- (Queries)     |                           |           |
|  | (store_intel.db)    |        |         |                           |           |
|  +----------+----------+        |         |                           |           |
|             |                   v         v                           v           |
|             |           +-------+---------+---------------------------+--------+  |
|             +---------->|                  FASTAPI BACKEND                     |  |
|                         |      (Metrics Engine / Funnel / Live Stream API)     |  |
|                         +-------------------------+----------------------------+  |
|                                                   |                               |
|                                                   v (JSON APIs / M-JPEG Stream)   |
|                         +-------------------------+----------------------------+  |
|                         |             PREMIUM HTML5 LIVE DASHBOARD             |  |
|                         |      (Digital Twin Map / Chart.js / Event Ticker)    |  |
|                         +------------------------------------------------------+  |
+-----------------------------------------------------------------------------------+
```

---

## 2. Spatial Coordinate Logic & Camera Calibrations

Each CCTV camera monitors a specific physical region of the Purplle store. We map bounding box center-points `(cx, cy)` inside the 1920x1080 resolution frames to logical store layout zones:

### CAM 3: Main Entrance Door
*   **Purpose**: Count entrants and exits to calculate store footfall.
*   **Coordinate Logic**: A crossing boundary line is calibrated horizontally at `y = 550`.
*   **Direction Formula**:
    *   **Customer Entry**: If a person's tracking vector moves from `y > 550` (outside/corridor) to `y <= 550` (inside store).
    *   **Customer Exit**: If a person's tracking vector moves from `y < 550` (inside store) to `y >= 550` (outside/corridor).

### CAM 1: Skincare Zone (Top Row)
*   **Purpose**: Track dwell times and shelves interaction.
*   **Calibration Formula (X-axis on 1920 width)**:
    *   `0 <= cx < 550`: *EB Korean & The Face Shop* shelves.
    *   `550 <= cx < 1100`: *Good Vibes & DermDoc* shelves.
    *   `1100 <= cx < 1500`: *Minimalist & Aqualogica* shelves.
    *   `1500 <= cx <= 1920`: *Lakme Skin & Accessories* shelves.

### CAM 2: Makeup Zone (Bottom Row)
*   **Purpose**: Track makeup section shopping and testing chair occupancy.
*   **Calibration Formula (X-axis on 1920 width)**:
    *   `1300 <= cx <= 1920`: *Maybelline & Faces Canada* shelves.
    *   `800 <= cx < 1300`: *Lakme & Colorbar + Sugar* shelves.
    *   `400 <= cx < 800`: *Swiss Beauty & Renee NY Bae* shelves.
    *   `0 <= cx < 400`: *Alps Goodness & Streax* shelves / Testing chairs.

### CAM 4: Restricted Inventory Backroom
*   **Purpose**: Security monitoring of restricted backroom storage.
*   **Anomaly Logic**: Any person detected in CAM 4 frame is audited. If the tracking ID does not match a validated employee tag, the system triggers a **CRITICAL** severity `restricted_entry` security anomaly.

### CAM 5: Cash Billing Counter
*   **Purpose**: Track cashier presence, customer queue count, and checkout speeds.
*   **Coordinate Logic**:
    *   **Cashier Area**: `cx < 800`.
    *   **Checkout Queue**: `cx >= 800`.
    *   **Operational Anomaly**: If `occupancy(cx >= 800) > 0` (customers waiting) and `occupancy(cx < 800) == 0` (cashier absent), the system triggers a **HIGH** severity `cashier_unattended` operational alert.

---

## 3. Database Schema

The SQLite database (`store_intelligence.db`) consists of four optimized tables:

### Table `events`
Holds all physical journey transitions.
*   `id`: INTEGER PRIMARY KEY AUTOINCREMENT
*   `timestamp`: TEXT (ISO 8601 string)
*   `cam_id`: TEXT (e.g. "CAM 1")
*   `track_id`: INTEGER (tracking index)
*   `event_type`: TEXT (`CUSTOMER_ENTRY`, `CUSTOMER_EXIT`, `ZONE_ENTRY`, `ZONE_EXIT`, `INTERACTION`, `QUEUE_WAIT`)
*   `details`: TEXT (JSON payload with zone names or queue lengths)

### Table `live_occupancy`
Stores real-time counts for time-series charts.
*   `timestamp`: TEXT
*   `zone`: TEXT (`Skincare`, `Makeup`, `Backroom`, `Checkout`, `Store`)
*   `count`: INTEGER

### Table `anomalies`
Stores operational security flags.
*   `id`: INTEGER PRIMARY KEY AUTOINCREMENT
*   `timestamp`: TEXT
*   `cam_id`: TEXT
*   `anomaly_type`: TEXT (`restricted_entry`, `cashier_unattended`, `high_dwell_time`)
*   `severity`: TEXT (`HIGH`, `MEDIUM`, `LOW`)
*   `details`: TEXT (JSON description)
*   `status`: TEXT (`ACTIVE`, `RESOLVED`)

---

## 4. API Endpoints

FastAPI exposes the following production endpoints:

| Endpoint | Method | Response Description |
|---|---|---|
| `/metrics` | `GET` | Compiles live store metrics (conversion rate, entries, exits, active shoppers, sales NMV) |
| `/funnel` | `GET` | Computes a session-based conversion funnel drop-off array |
| `/anomalies` | `GET` | Lists active security alerts and unattended desk logs |
| `/events` | `GET` | Exposes filterable raw journey events |
| `/camera_stream/{cam_id}` | `GET` | Streams M-JPEG processed camera feeds with YOLOv11 tracking frames |

---

## 5. Enterprise Scaling Strategy

Deploying this localized prototype across a nationwide chain of **500 stores** requires a hybrid **Edge + Cloud** architecture:

```
+--------------------------------------------------+
|                    EACH STORE                    |
|                                                  |
|  CCTV Cameras ---> Edge Mini-PC (YOLOv11)        |
|                         |                        |
|                         v                        |
|             Lightweight MQTT/HTTPS Event Stream  |
+-------------------------+------------------------+
                          |
                          v (Network)
+--------------------------------------------------+
|                   CLOUD LAYER                    |
|                                                  |
|              Apache Kafka Message Bus            |
|                         |                        |
|                         v                        |
|       Spark/Flink Stream Analytics Engine        |
|             |                         |          |
|             v                         v          |
|    ClickHouse Database         Central Dashboard |
|      (Chain-wide BI)            (Chain Operations)|
+--------------------------------------------------+
```

1.  **Distributed Edge Computing**: YOLOv11 tracking runs locally on high-efficiency, cost-effective edge computing boxes (such as NVIDIA Jetson Orin Nano) inside each store. Bounding boxes are processed locally so that high-bandwidth raw video feeds never leave the store, preserving network bandwidth and ensuring absolute customer privacy.
2.  **Lightweight Streaming Bus**: Rather than transmitting raw videos, edge boxes stream only **lightweight JSON events** (under 1KB per event) over secure MQTT or HTTPS to a centralized cloud message broker (**Apache Kafka**).
3.  **Cross-Camera Re-Identification (Re-ID)**: To track shoppers across overlapping camera zones without double-counting, we extract a **128-dimensional appearance feature vector (embedding)** from YOLOv11 bounding boxes. A centralized tracker computes Cosine Similarity embeddings to seamlessly link a shopper's identity as they navigate through camera blind spots or across multiple zone feeds.
