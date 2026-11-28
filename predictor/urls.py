from django.urls import path
from . import views

urlpatterns = [
    path('',                        views.landing,          name='landing'),
    path('dashboard/',              views.dashboard,         name='dashboard'),
    path('predict/',                views.predict_view,      name='predict'),
    path('result/<int:record_id>/', views.result_view,       name='result'),
    path('patient/<int:pk>/',       views.patient_detail,    name='patient_detail'),
    path('patients/',               views.patient_list,      name='patient_list'),
    path('compare/<int:record_id>/',views.compare_view,      name='compare'),

    # AJAX endpoints
    path('ajax/whatif/',            views.ajax_whatif,       name='ajax_whatif'),
    path('ajax/compare/',           views.ajax_compare,      name='ajax_compare'),
    path('batch/',                  views.batch_upload,      name='batch_upload'),
path('batch/result/',           views.batch_result,      name='batch_result'),
path('result/<int:record_id>/pdf/', views.download_pdf, name='download_pdf'),
]