from django.contrib import admin
from .models import Patient, PredictionRecord

@admin.register(Patient)
class PatientAdmin(admin.ModelAdmin):
    list_display = ['name', 'sex', 'doctor', 'created_at']
    list_filter  = ['sex', 'doctor']
    search_fields = ['name']

@admin.register(PredictionRecord)
class PredictionRecordAdmin(admin.ModelAdmin):
    list_display = ['patient', 'model_used', 'risk_category', 'risk_score', 'created_at']
    list_filter  = ['model_used', 'risk_category']
    search_fields = ['patient__name']