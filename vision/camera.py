"""
ReMotion - camera sources.

Every source has the same interface, so the rest of the code does not care
which camera is plugged in:

    with open_camera("oak") as cam:      # or "webcam"
        rgb, depth_mm = cam.read()       # depth_mm is None for the webcam, and for the
                                         # OAK unless open_camera("oak", enable_depth=True)
        cam.intrinsics                   # (fx, fy, cx, cy) or None

Stereo depth is OFF by default: the live pipeline uses MediaPipe's 3D landmarks,
so computing depth on every frame only costs USB bandwidth and Pi time.
"""
import cv2

SIZE = (640, 400)


class WebcamSource:
    def __init__(self, index=0):
        self.index = index
        self.intrinsics = None
        self.cap = None

    def __enter__(self):
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            raise RuntimeError("Webcam not found. Check camera permission or try another index.")
        return self

    def read(self):
        ok, frame = self.cap.read()
        return (frame if ok else None), None

    def __exit__(self, *exc):
        if self.cap is not None:
            self.cap.release()


class OakSource:
    """
    OAK-D Pro: colour image plus depth aligned to it.
    size:     (640, 400) is fast; (1280, 800) gives more pixels per joint when
              the person is far away, at some cost in speed.
    subpixel: finer depth steps, much better accuracy beyond ~2 m.
    """

    def __init__(self, ir_dots=0.5, size=SIZE, subpixel=True, enable_depth=False):
        self.ir_dots = ir_dots
        self.size = tuple(size)
        self.subpixel = subpixel
        self.enable_depth = enable_depth
        self.q_depth = None
        self.intrinsics = None
        self.device = None

    def __enter__(self):
        import depthai as dai

        if not dai.Device.getAllAvailableDevices():
            raise RuntimeError("No OAK device found. Check the USB cable.")
        self.pipeline = dai.Pipeline()
        self.device = self.pipeline.getDefaultDevice()

        cam = self.pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
        rgb_out = cam.requestOutput(self.size, dai.ImgFrame.Type.BGR888i)
        self.q_rgb = rgb_out.createOutputQueue(maxSize=4, blocking=False)
        if self.enable_depth:                # only build the stereo pair when someone uses it
            stereo = self.pipeline.create(dai.node.StereoDepth).build(autoCreateCameras=True)
            stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
            stereo.setOutputSize(*self.size)
            stereo.setLeftRightCheck(True)       # removes wrong depth at object edges
            stereo.setSubpixel(self.subpixel)    # finer depth for far-away joints
            self.q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        k = self.device.readCalibration().getCameraIntrinsics(
            dai.CameraBoardSocket.CAM_A, self.size[0], self.size[1])
        self.intrinsics = (k[0][0], k[1][1], k[0][2], k[1][2])   # fx, fy, cx, cy

        self.pipeline.start()
        if self.ir_dots and self.enable_depth:   # the dots only help stereo matching
            self.device.setIrLaserDotProjectorIntensity(self.ir_dots)
        return self

    def read(self):
        if not self.pipeline.isRunning():
            return None, None
        rgb = self.q_rgb.get().getCvFrame()
        depth = self.q_depth.get().getFrame() if self.q_depth is not None else None
        return rgb, depth

    def __exit__(self, *exc):
        try:
            self.pipeline.stop()
        except Exception:
            pass


def open_camera(kind="oak", enable_depth=False, **kwargs):
    """'oak' for the OAK-D Pro, 'webcam' for the laptop camera (which never has depth)."""
    if kind == "oak":
        return OakSource(enable_depth=enable_depth, **kwargs)
    return WebcamSource(**kwargs)
