import cv2

class LPRVisualizer:
    def __init__(self, panel_width=440):
        self.panel_width = panel_width

    def draw(self, frame, vehicles, fps=0.0):
        canvas = frame.copy()
        for item in vehicles:
            x1, y1, x2, y2 = item["box"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (40, 210, 255), 2)
            title = f'#{item["track_id"]} {item["brand"]} {item["brand_conf"]:.0%}'
            cv2.putText(canvas, title, (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 210, 255), 2)
            if item["plate_text"]:
                cv2.putText(canvas, item["plate_text"], (x1, min(canvas.shape[0]-8, y2+22)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            for px1, py1, px2, py2 in item["plate_boxes"]:
                cv2.rectangle(canvas, (px1, py1), (px2, py2), (0, 255, 0), 2)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (min(self.panel_width, canvas.shape[1]), 104), (18, 24, 32), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
        cv2.putText(canvas, "VEHICLE ANALYTICS HUD", (14, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        cv2.putText(canvas, f"Vehicles: {len(vehicles)}   FPS: {fps:.1f}", (14, 54),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 230, 255), 2)
        known = sum(bool(v["plate_text"]) for v in vehicles)
        cv2.putText(canvas, f"Readable plates: {known}", (14, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 255, 130), 2)
        return canvas
