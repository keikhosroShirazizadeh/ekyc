// Machine reason codes from the backend -> what the person should do about it.
const MESSAGES = {
  missing_image: 'تصویری دریافت نشد. دوباره عکس بگیرید.',
  unreadable_image: 'فایل تصویر قابل خواندن نبود.',
  no_face_detected: 'چهره‌ای پیدا نشد. صورتتان را داخل کادر قرار دهید.',
  face_too_small: 'کمی به دوربین نزدیک‌تر شوید.',
  image_blurry: 'تصویر تار است. دوربین را ثابت نگه دارید.',
  bad_lighting: 'نور مناسب نیست. روبه‌روی یک منبع نور بایستید.',
  face_not_frontal: 'مستقیم به دوربین نگاه کنید.',
  presentation_attack_suspected: 'تصویر زنده تشخیص داده نشد. لطفاً از چهره واقعی خودتان و بدون نمایشگر یا عکس چاپی استفاده کنید.',
  antispoof_model_missing: 'مدل تشخیص جعل بارگذاری نشده است.',
  missing_video: 'ویدیویی دریافت نشد.',
  no_video_stream: 'ویدیو تصویر ندارد.',
  no_audio_stream: 'صدا ضبط نشده است. دسترسی میکروفون را بررسی کنید.',
  bad_duration: 'مدت ضبط مناسب نبود. طبق زمان اعلام‌شده ضبط کنید.',
  too_few_frames: 'ویدیو خیلی کوتاه است.',
  challenge_expired: 'مهلت این مرحله تمام شد. چالش جدید بگیرید.',
  challenge_not_issued: 'چالش صادر نشده است. صفحه را تازه کنید.',
  face_lost_during_capture: 'در بخشی از ضبط، چهره از کادر خارج شد.',
  head_movement_not_matching_challenge: 'ترتیب چرخش سر با چیزی که خواسته شد یکی نبود.',
  insufficient_head_motion: 'چرخش سر کافی نبود. کامل‌تر بچرخید.',
  discontinuous_motion: 'حرکت سر پیوسته نبود.',
  possible_video_splice: 'ویدیو نشانه‌های ویرایش یا برش دارد.',
  face_mismatch_with_selfie: 'چهره با عکس مرحله اول یکی نیست.',
  invalid_national_id: 'کد ملی معتبر نیست.',
  invalid_first_name: 'نام را کامل وارد کنید.',
  invalid_last_name: 'نام خانوادگی را کامل وارد کنید.',
  invalid_birth_date: 'تاریخ تولد را به شکل ۱۳۷۰/۰۵/۱۲ وارد کنید.',
  identity_mismatch: 'اطلاعات واردشده با سوابق سرویس استعلام مطابقت ندارد.',
  identity_service_unavailable: 'سرویس استعلام در دسترس نیست. کمی بعد دوباره تلاش کنید.',
  audio_video_out_of_sync: 'حرکت لب با صدا هم‌زمان نیست. جمله را همین حالا مقابل دوربین بگویید.',
  avsync_model_missing: 'مدل هم‌زمانی صدا و تصویر بارگذاری نشده است.',
  mouth_not_moving: 'حرکتی در لب‌ها دیده نشد. جمله را بلند بخوانید.',
  media_reused: 'این ویدیو قبلاً استفاده شده است.',
  recorded_before_challenge: 'ویدیو پیش از نمایش جمله ضبط شده است.',
  spoken_sentence_mismatch: 'جمله گفته‌شده با جمله نمایش‌داده‌شده یکی نبود.',
  completion_hook_failed: 'ثبت نهایی در سامانه مقصد انجام نشد.',
  glare_detected: 'بازتاب نور روی کارت افتاده است.',
  resolution_too_low: 'کیفیت تصویر پایین است.'
}

export function reasonText(code) {
  if (MESSAGES[code]) return MESSAGES[code]
  if (code?.startsWith('internal_error')) return 'خطای داخلی سرویس. دوباره تلاش کنید.'
  return code
}
