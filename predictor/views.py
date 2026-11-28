import json
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.views.decorators.http import require_POST
from django.contrib import messages

from .models import Patient, PredictionRecord
from .ml_engine import (
    predict, whatif_analysis, compare_all_models,
    FEATURE_NAMES, FEATURE_META, MODEL_DISPLAY_NAMES
)

# ── Landing ───────────────────────────────────────────────────
def landing(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    return render(request, 'predictor/landing.html')

# ── Dashboard ─────────────────────────────────────────────────
@login_required
def dashboard(request):
    user = request.user
    if user.is_doctor():
        patients      = Patient.objects.filter(doctor=user)
        recent_preds  = PredictionRecord.objects.filter(
            patient__doctor=user
        ).select_related('patient')[:10]
        high_risk     = PredictionRecord.objects.filter(
            patient__doctor=user, risk_category='High'
        ).count()
        total_preds   = PredictionRecord.objects.filter(
            patient__doctor=user
        ).count()
        context = {
            'patients':     patients,
            'recent_preds': recent_preds,
            'high_risk':    high_risk,
            'total_preds':  total_preds,
            'patient_count': patients.count(),
        }
    else:
        try:
            patient      = Patient.objects.get(user=user)
            predictions  = patient.predictions.all()[:10]
            latest       = predictions.first()
        except Patient.DoesNotExist:
            patient     = None
            predictions = []
            latest      = None
        context = {
            'patient':     patient,
            'predictions': predictions,
            'latest':      latest,
        }
    return render(request, 'predictor/dashboard.html', context)

# ── Predict ───────────────────────────────────────────────────
@login_required
def predict_view(request):
    user = request.user

    # Doctors pick a patient, patients use their own profile
    if user.is_doctor():
        patients = Patient.objects.filter(doctor=user)
    else:
        patients = None

    if request.method == 'POST':
        model_name = request.POST.get('model_name', 'gradient_boosting')

        # Get or create patient
        if user.is_doctor():
            patient_id = request.POST.get('patient_id')
            if patient_id == 'new':
                patient = Patient.objects.create(
                    doctor    = user,
                    name      = request.POST.get('patient_name', 'Unknown'),
                    age       = int(request.POST.get('Age', 1)),
                    sex       = int(request.POST.get('Sex', 0)),
                )
            else:
                patient = get_object_or_404(Patient, pk=patient_id, doctor=user)
        else:
            patient, _ = Patient.objects.get_or_create(
                user   = user,
                defaults={
                    'name': user.get_full_name() or user.username,
                    'age':  int(request.POST.get('Age', 1)),
                    'sex':  int(request.POST.get('Sex', 0)),
                }
            )

        # Build feature dict
        feature_values = {}
        for f in FEATURE_NAMES:
            feature_values[f] = float(request.POST.get(f, 0))

        # Run prediction
        result = predict(feature_values, model_name)

        # Save to DB
        record = PredictionRecord.objects.create(
            patient          = patient,
            model_used       = model_name,
            prediction       = result['prediction'],
            risk_score       = result['risk_score'],
            risk_category    = result['risk_category'],
            shap_values_json = result['shap_json'],
            advice           = '\n'.join(result['advice']),
            **{f: feature_values[f] for f in FEATURE_NAMES}
        )
        return redirect('result', record_id=record.id)

    context = {
        'feature_meta': FEATURE_META,
        'feature_names': FEATURE_NAMES,
        'models': MODEL_DISPLAY_NAMES,
        'patients': patients,
    }
    return render(request, 'predictor/predict.html', context)

# ── Result ────────────────────────────────────────────────────
@login_required
def result_view(request, record_id):
    record     = get_object_or_404(PredictionRecord, pk=record_id)
    shap_dict  = json.loads(record.shap_values_json)
    top_shap   = list(shap_dict.items())[:10]
    advice     = record.advice.split('\n') if record.advice else []

    # What-if data for top continuous feature
    feature_values = {f: getattr(record, f) for f in FEATURE_NAMES}
    whatif_bmi     = whatif_analysis(feature_values, record.model_used, 'BMI')
    whatif_age     = whatif_analysis(feature_values, record.model_used, 'Age')

    context = {
        'record':      record,
        'shap_data':   json.dumps(top_shap),
        'advice':      advice,
        'whatif_bmi':  json.dumps(whatif_bmi),
        'whatif_age':  json.dumps(whatif_age),
        'risk_percent': record.risk_score * 100,
    }
    return render(request, 'predictor/result.html', context)

# ── Patient Detail ────────────────────────────────────────────
@login_required
def patient_detail(request, pk):
    patient     = get_object_or_404(Patient, pk=pk)
    predictions = patient.predictions.all()

    # Timeline data
    timeline = [
        {'date': p.created_at.strftime('%d %b %Y'), 'score': round(p.risk_score * 100, 1)}
        for p in reversed(list(predictions))
    ]

    context = {
        'patient':     patient,
        'predictions': predictions,
        'timeline':    json.dumps(timeline),
        'latest':      predictions.first(),
    }
    return render(request, 'predictor/patient_detail.html', context)

# ── Patient List ──────────────────────────────────────────────
@login_required
def patient_list(request):
    if not request.user.is_doctor():
        return redirect('dashboard')
    patients = Patient.objects.filter(doctor=request.user)
    return render(request, 'predictor/patient_list.html', {'patients': patients})

# ── Compare View ──────────────────────────────────────────────
@login_required
def compare_view(request, record_id):
    record         = get_object_or_404(PredictionRecord, pk=record_id)
    feature_values = {f: getattr(record, f) for f in FEATURE_NAMES}
    comparison     = compare_all_models(feature_values)
    context = {
        'record':     record,
        'comparison': comparison,
        'comp_json':  json.dumps(comparison),
    }
    return render(request, 'predictor/compare.html', context)

# ── AJAX: What-If ─────────────────────────────────────────────
@login_required
def ajax_whatif(request):
    data           = json.loads(request.body)
    feature_values = data.get('feature_values', {})
    vary_feature   = data.get('vary_feature', 'BMI')
    model_name     = data.get('model_name', 'gradient_boosting')
    result         = whatif_analysis(feature_values, model_name, vary_feature)
    return JsonResponse(result)

# ── AJAX: Compare ─────────────────────────────────────────────
@login_required
def ajax_compare(request):
    data           = json.loads(request.body)
    feature_values = data.get('feature_values', {})
    result         = compare_all_models(feature_values)
    return JsonResponse({'comparison': result})

import csv
import io
from django.http import HttpResponse

@login_required
def batch_upload(request):
    if request.GET.get('download_sample') == '1':
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="sample_batch.csv"'
        writer = csv.writer(response)
        writer.writerow(['Name'] + FEATURE_NAMES)
        writer.writerow(['John Doe', 1,1,1,35,0,0,0,1,1,1,0,1,0,3,5,5,0,1,9,5,6])
        writer.writerow(['Jane Doe', 0,0,1,22,0,0,0,1,1,1,0,1,0,1,0,0,0,0,4,6,8])
        return response
    if request.method == 'POST' and request.FILES.get('csv_file'):
        csv_file = request.FILES['csv_file']
        model_name = request.POST.get('model_name', 'gradient_boosting')

        # Read CSV
        decoded = csv_file.read().decode('utf-8')
        reader  = csv.DictReader(io.StringIO(decoded))

        results = []
        errors  = []

        for i, row in enumerate(reader):
            try:
                feature_values = {f: float(row[f]) for f in FEATURE_NAMES}
                result = predict(feature_values, model_name)
                results.append({
                    'row':          i + 1,
                    'name':         row.get('Name', f'Patient {i+1}'),
                    'risk_percent': result['risk_percent'],
                    'risk_category': result['risk_category'],
                    'prediction':   result['prediction'],
                    'top_factor':   list(result['shap_values'].keys())[0],
                })
            except Exception as e:
                errors.append(f"Row {i+1}: {str(e)}")

        request.session['batch_results'] = results
        request.session['batch_model']   = model_name
        request.session['batch_errors']  = errors

        return redirect('batch_result')

    return render(request, 'predictor/batch_upload.html', {
        'models': MODEL_DISPLAY_NAMES,
        'sample_features': FEATURE_NAMES,
    })

@login_required
def batch_result(request):
    results    = request.session.get('batch_results', [])
    model_name = request.session.get('batch_model', '')
    errors     = request.session.get('batch_errors', [])

    # Download as CSV
    if request.GET.get('download') == 'csv':
        response = HttpResponse(content_type='text/csv')
        response['Content-Disposition'] = 'attachment; filename="diabetiq_batch_results.csv"'
        writer = csv.writer(response)
        writer.writerow(['Patient', 'Risk Score (%)', 'Risk Category', 'Prediction', 'Top Risk Factor'])
        for r in results:
            writer.writerow([
                r['name'], r['risk_percent'],
                r['risk_category'],
                'Diabetic Risk' if r['prediction'] == 1 else 'Non-Diabetic',
                r['top_factor']
            ])
        return response

    high   = sum(1 for r in results if r['risk_category'] == 'High')
    medium = sum(1 for r in results if r['risk_category'] == 'Medium')
    low    = sum(1 for r in results if r['risk_category'] == 'Low')

    context = {
        'results':     results,
        'model_name':  model_name,
        'model_display': MODEL_DISPLAY_NAMES.get(model_name, model_name),
        'errors':      errors,
        'total':       len(results),
        'high':        high,
        'medium':      medium,
        'low':         low,
    }
    return render(request, 'predictor/batch_result.html', context)

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT

@login_required
def download_pdf(request, record_id):
    record    = get_object_or_404(PredictionRecord, pk=record_id)
    shap_dict = json.loads(record.shap_values_json)
    advice    = record.advice.split('\n') if record.advice else []

    # Setup
    buffer   = io.BytesIO()
    doc      = SimpleDocTemplate(buffer, pagesize=A4,
                                  rightMargin=2*cm, leftMargin=2*cm,
                                  topMargin=2*cm, bottomMargin=2*cm)
    elements = []
    styles   = getSampleStyleSheet()

    # Custom styles
    title_style = ParagraphStyle('Title', fontSize=22, fontName='Helvetica-Bold',
                                  textColor=colors.HexColor('#00d4ff'), spaceAfter=6, alignment=TA_CENTER)
    sub_style   = ParagraphStyle('Sub', fontSize=11, fontName='Helvetica',
                                  textColor=colors.HexColor('#a0aec0'), spaceAfter=4, alignment=TA_CENTER)
    heading_style = ParagraphStyle('Heading', fontSize=13, fontName='Helvetica-Bold',
                                    textColor=colors.HexColor('#8b5cf6'), spaceAfter=8, spaceBefore=16)
    body_style  = ParagraphStyle('Body', fontSize=10, fontName='Helvetica',
                                  textColor=colors.HexColor('#e2e8f0'), spaceAfter=6, leading=16)
    risk_color  = colors.HexColor(
        '#f72585' if record.risk_category == 'High' else
        '#ffd60a' if record.risk_category == 'Medium' else '#06ffa5'
    )

    # ── Header ────────────────────────────────────────────────
    elements.append(Paragraph("DiabetIQ", title_style))
    elements.append(Paragraph("AI-Powered Diabetes Risk Assessment Report", sub_style))
    elements.append(Spacer(1, 0.3*cm))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor('#00d4ff')))
    elements.append(Spacer(1, 0.5*cm))

    # ── Patient Info ──────────────────────────────────────────
    elements.append(Paragraph("Patient Information", heading_style))
    patient_data = [
        ['Patient Name', record.patient.name],
        ['Sex',          'Male' if record.patient.sex == 1 else 'Female'],
        ['Report Date',  record.created_at.strftime('%d %B %Y, %H:%M')],
        ['ML Model Used', record.get_model_used_display()],
        ['Model Accuracy', f"{json.loads(record.shap_values_json) and '75.4'}%"],
    ]
    pt = Table(patient_data, colWidths=[5*cm, 12*cm])
    pt.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#0d0d2b')),
        ('BACKGROUND', (1,0), (1,-1), colors.HexColor('#12123a')),
        ('TEXTCOLOR',  (0,0), (0,-1), colors.HexColor('#a0aec0')),
        ('TEXTCOLOR',  (1,0), (1,-1), colors.HexColor('#ffffff')),
        ('FONTNAME',   (0,0), (0,-1), 'Helvetica-Bold'),
        ('FONTSIZE',   (0,0), (-1,-1), 10),
        ('PADDING',    (0,0), (-1,-1), 8),
        ('GRID',       (0,0), (-1,-1), 0.5, colors.HexColor('#1a1a4e')),
        ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.HexColor('#0d0d2b'), colors.HexColor('#12123a')]),
    ]))
    elements.append(pt)
    elements.append(Spacer(1, 0.5*cm))

    # ── Risk Score ────────────────────────────────────────────
    elements.append(Paragraph("Risk Assessment", heading_style))
    risk_data = [
        ['Risk Score', 'Risk Category', 'Prediction'],
        [
            f"{record.risk_score * 100:.1f}%",
            record.risk_category,
            'Diabetic Risk' if record.prediction == 1 else 'Non-Diabetic'
        ]
    ]
    rt = Table(risk_data, colWidths=[5.7*cm, 5.7*cm, 5.7*cm])
    rt.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#0d0d2b')),
        ('TEXTCOLOR',   (0,0), (-1,0), colors.HexColor('#a0aec0')),
        ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
        ('BACKGROUND',  (0,1), (-1,1), colors.HexColor('#12123a')),
        ('TEXTCOLOR',   (0,1), (0,1), risk_color),
        ('TEXTCOLOR',   (1,1), (1,1), risk_color),
        ('TEXTCOLOR',   (2,1), (2,1), risk_color),
        ('FONTNAME',    (0,1), (-1,1), 'Helvetica-Bold'),
        ('FONTSIZE',    (0,1), (-1,1), 14),
        ('FONTSIZE',    (0,0), (-1,0), 10),
        ('ALIGN',       (0,0), (-1,-1), 'CENTER'),
        ('VALIGN',      (0,0), (-1,-1), 'MIDDLE'),
        ('PADDING',     (0,0), (-1,-1), 12),
        ('GRID',        (0,0), (-1,-1), 0.5, colors.HexColor('#1a1a4e')),
    ]))
    elements.append(rt)
    elements.append(Spacer(1, 0.5*cm))

    # ── SHAP Feature Importance ───────────────────────────────
    elements.append(Paragraph("Top Feature Contributions (SHAP Values)", heading_style))
    elements.append(Paragraph(
        "Positive values increase diabetes risk. Negative values decrease risk.",
        ParagraphStyle('note', fontSize=9, textColor=colors.HexColor('#a0aec0'), spaceAfter=8)
    ))

    shap_header = [['Feature', 'SHAP Value', 'Direction']]
    shap_rows   = []
    for fname, val in list(shap_dict.items())[:10]:
        direction = '↑ Increases Risk' if val > 0.01 else '↓ Decreases Risk' if val < -0.01 else '~ Neutral'
        shap_rows.append([fname, f"{val:+.4f}", direction])

    shap_table_data = shap_header + shap_rows
    st = Table(shap_table_data, colWidths=[7*cm, 4*cm, 6*cm])
    st.setStyle(TableStyle([
        ('BACKGROUND',  (0,0), (-1,0), colors.HexColor('#0d0d2b')),
        ('TEXTCOLOR',   (0,0), (-1,0), colors.HexColor('#a0aec0')),
        ('FONTNAME',    (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE',    (0,0), (-1,-1), 9),
        ('PADDING',     (0,0), (-1,-1), 7),
        ('GRID',        (0,0), (-1,-1), 0.5, colors.HexColor('#1a1a4e')),
        ('ROWBACKGROUNDS', (1,0), (-1,-1), [colors.HexColor('#0d0d2b'), colors.HexColor('#12123a')]),
        ('TEXTCOLOR',   (0,1), (-1,-1), colors.HexColor('#e2e8f0')),
    ]))
    elements.append(st)
    elements.append(Spacer(1, 0.5*cm))

    # ── Personalized Advice ───────────────────────────────────
    elements.append(Paragraph("Personalized Health Advice", heading_style))
    for i, line in enumerate(advice):
        if line.strip():
            elements.append(Paragraph(f"• {line}", body_style))
    elements.append(Spacer(1, 0.5*cm))

    # ── Disclaimer ────────────────────────────────────────────
    elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor('#1a1a4e')))
    elements.append(Spacer(1, 0.3*cm))
    elements.append(Paragraph(
        "⚠️ Disclaimer: This report is generated by an AI model trained on the CDC BRFSS 2015 dataset. "
        "It is intended for informational purposes only and should not replace professional medical advice. "
        "Please consult a qualified healthcare provider for diagnosis and treatment.",
        ParagraphStyle('disclaimer', fontSize=8, textColor=colors.HexColor('#718096'),
                        leading=13, alignment=TA_CENTER)
    ))

    # Build PDF
    doc.build(elements)
    buffer.seek(0)

    response = HttpResponse(buffer, content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="DiabetIQ_{record.patient.name}_{record.created_at.strftime("%Y%m%d")}.pdf"'
    return response