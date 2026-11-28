from django.db import models
from accounts.models import CustomUser

class Patient(models.Model):
    user = models.OneToOneField(
        CustomUser, on_delete=models.CASCADE,
        null=True, blank=True, related_name='patient_profile'
    )
    doctor = models.ForeignKey(
        CustomUser, on_delete=models.SET_NULL,
        null=True, blank=True, related_name='patients'
    )
    name = models.CharField(max_length=100)
    age = models.IntegerField()
    sex = models.IntegerField(choices=[(0, 'Female'), (1, 'Male')])
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name

class PredictionRecord(models.Model):
    MODEL_CHOICES = [
        ('logistic_regression', 'Logistic Regression'),
        ('decision_tree',       'Decision Tree'),
        ('random_forest',       'Random Forest'),
        ('svm',                 'SVM'),
        ('knn',                 'KNN'),
        ('gradient_boosting',   'Gradient Boosting'),
    ]

    patient        = models.ForeignKey(Patient, on_delete=models.CASCADE, related_name='predictions')
    model_used     = models.CharField(max_length=30, choices=MODEL_CHOICES)
    prediction     = models.IntegerField()          # 0 or 1
    risk_score     = models.FloatField()            # probability 0-1
    risk_category  = models.CharField(max_length=10)  # Low / Medium / High

    # All 21 input features
    HighBP              = models.FloatField()
    HighChol            = models.FloatField()
    CholCheck           = models.FloatField()
    BMI                 = models.FloatField()
    Smoker              = models.FloatField()
    Stroke              = models.FloatField()
    HeartDiseaseorAttack= models.FloatField()
    PhysActivity        = models.FloatField()
    Fruits              = models.FloatField()
    Veggies             = models.FloatField()
    HvyAlcoholConsump   = models.FloatField()
    AnyHealthcare       = models.FloatField()
    NoDocbcCost         = models.FloatField()
    GenHlth             = models.FloatField()
    MentHlth            = models.FloatField()
    PhysHlth            = models.FloatField()
    DiffWalk            = models.FloatField()
    Sex                 = models.FloatField()
    Age                 = models.FloatField()
    Education           = models.FloatField()
    Income              = models.FloatField()

    shap_values_json = models.TextField(blank=True)  # stored as JSON string
    advice           = models.TextField(blank=True)
    created_at       = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.patient.name} | {self.model_used} | {self.risk_category}"