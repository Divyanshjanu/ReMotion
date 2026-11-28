"""
ReMotion - first OAK-D Pro test (depthai 3.x).

Shows two windows:
  - the colour camera, with the distance (in cm) to whatever is at the centre cross
  - the depth map: near = warm colours, far = cool colours, black = unknown

Run from the ReMotion folder:  python -m experiments.oak_test
Keys:  I = toggle the IR dot projector (better depth on plain walls / in the dark)
       Q = quit
"""
import cv2
import depthai as dai
import numpy as np

SIZE = (640, 400)


def colour_depth(depth_mm, max_mm=4000):
    """uint16 depth in millimetres -> colour image (0 = no depth -> black)."""
    clipped = np.clip(depth_mm, 0, max_mm).astype(np.float32)
    scaled = (255 - clipped / max_mm * 255).astype(np.uint8)
    coloured = cv2.applyColorMap(scaled, cv2.COLORMAP_JET)
    coloured[depth_mm == 0] = 0
    return coloured


def centre_distance(depth_mm, half=10):
    """Median depth (mm) in a small box at the centre, ignoring unknown pixels."""
    h, w = depth_mm.shape
    patch = depth_mm[h // 2 - half:h // 2 + half, w // 2 - half:w // 2 + half]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else None


def main():
    devices = dai.Device.getAllAvailableDevices()
    if not devices:
        print("No OAK device found. Check the cable (it must carry data, not only power).")
        return
    print(f"Found {len(devices)} OAK device(s).")

    with dai.Pipeline() as pipeline:
        device = pipeline.getDefaultDevice()
        print("Camera:", device.getDeviceName(), "| USB speed:", device.getUsbSpeed().name)

        cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        rgb_out = cam.requestOutput(SIZE, dai.ImgFrame.Type.BGR888i)

        stereo = pipeline.create(dai.node.StereoDepth).build(autoCreateCameras=True)
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)   # depth lines up with the colour image
        stereo.setOutputSize(*SIZE)

        q_rgb = rgb_out.createOutputQueue(maxSize=4, blocking=False)
        q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()
        ir_on = False
        while pipeline.isRunning():
            rgb = q_rgb.get().getCvFrame()
            depth = q_depth.get().getFrame()        # uint16, millimetres

            dist = centre_distance(depth)
            h, w = rgb.shape[:2]
            cv2.drawMarker(rgb, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
            text = f"Centre: {dist / 10:.0f} cm" if dist else "Centre: no depth"
            cv2.putText(rgb, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.putText(rgb, f"IR dots: {'ON' if ir_on else 'OFF'}  (press I)", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

            cv2.imshow("OAK-D Pro - colour", rgb)
            cv2.imshow("OAK-D Pro - depth", colour_depth(depth))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("i"):
                ir_on = not ir_on
                device.setIrLaserDotProjectorIntensity(0.5 if ir_on else 0.0)

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
