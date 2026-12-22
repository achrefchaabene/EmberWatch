"""Map a Role A v1 alert to a restricted M5 review request, without editing it."""
from copy import deepcopy

def normalize_m2_alert(alert):
    if alert.get('schema_version')!='1.0':raise ValueError('Expected detection schema 1.0')
    if alert.get('coordinate_frame')!='original_image_pixels':raise ValueError('Original-image coordinates required')
    fields=['alert_id','camera_id','image_width','image_height','t_first_detection','box','smoke_base_px','status']
    if any(k not in alert for k in fields):raise ValueError('Missing Role A/M5 field: '+', '.join(k for k in fields if k not in alert))
    if alert['status'] not in ('PENDING_CONFIRMATION','CONFIRMED','DISMISSED'):raise ValueError('Unknown human detection status')
    return dict(alert_id=alert['alert_id'],camera_id=alert['camera_id'],
        image_size=[alert['image_width'],alert['image_height']],timestamp=alert['t_first_detection'],
        box=deepcopy(alert['box']),smoke_base_pixel=deepcopy(alert['smoke_base_px']),
        location_policy='bearing_only',ground_contact_verified=False,
        calibration_applicability_verified=False,smoke_base_method=alert.get('smoke_base_method','unverified supplied point'),
        detection_status=alert['status'])
